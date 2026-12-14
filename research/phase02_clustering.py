"""Phase 2. Compare clustering of SO-101 joint states and action commands."""

from hashlib import file_digest
import csv
import json
from pathlib import Path
import resource
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/phase02")
SPLIT_HASH = "f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd"
STATE, ACTION = "observation.state", "action"
SEED = 42
PER_EPISODE = 3
MIN_COVERAGE = 0.90
METHODS = ("kmeans", "minibatch", "gmm", "dbscan")
K_VALUES = (2, 4, 6, 8, 12)
EPS_QUANTILES = (0.50, 0.70, 0.85, 0.95)
MIN_SAMPLES = 12


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_input():
    manifests = [p for p in INPUT.rglob("episode_split.json") if digest(p) == SPLIT_HASH]
    if len(manifests) != 1:
        raise ValueError("Mount the Phase 1 output with the verified frozen split")
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text())
    roots = [INPUT / "datasets/geekdele/so101-bench-real-sample/so101_bench_sample",
             INPUT / "so101-bench-real-sample/so101_bench_sample"]
    root = next((path for path in roots if (path / "meta/info.json").is_file()), None)
    if root is None:
        raise FileNotFoundError("Mounted real dataset is missing")
    for relative, expected in manifest["input_hashes"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Input fingerprint differs for {relative}")
    parameters = np.load(manifest_path.with_name("pca_parameters.npz"))
    info = json.loads((root / "meta/info.json").read_text())
    return root, manifest, parameters, info


def sample_frames(root, manifest):
    episodes, states, actions = [], [], []
    for path in sorted((root / "data").rglob("*.parquet")):
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=65_536, columns=["episode_index", STATE, ACTION]):
                episodes.append(batch.column(0).to_numpy())
                for i, storage in ((1, states), (2, actions)):
                    vector = batch.column(i)
                    values = pc.list_flatten(vector)
                    if vector.null_count or values.null_count or not np.all(pc.list_value_length(vector).to_numpy() == 6):
                        raise ValueError(f"Invalid six-element vector in {path.name}")
                    storage.append(values.to_numpy().reshape(-1, 6))
    episodes = np.concatenate(episodes)
    order = np.argsort(episodes, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(episodes[order])) + 1)
    rows = {int(episodes[group[0]]): group for group in groups}
    states, actions = np.concatenate(states), np.concatenate(actions)
    rng = np.random.default_rng(SEED)
    samples = {}
    for split, ids in manifest["episode_ids"].items():
        index = np.concatenate([rng.choice(rows[ep], min(PER_EPISODE, len(rows[ep])), replace=False) for ep in ids])
        samples[split] = {STATE: states[index].astype(np.float64), ACTION: actions[index].astype(np.float64)}
        if not all(np.isfinite(matrix).all() for matrix in samples[split].values()):
            raise ValueError(f"Nonfinite {split} values")
    return samples


def fit_model(method, value, matrix, distances):
    start = perf_counter()
    eps = None
    if method == "kmeans":
        model = KMeans(n_clusters=value, n_init=10, random_state=SEED).fit(matrix)
    elif method == "minibatch":
        model = MiniBatchKMeans(n_clusters=value, n_init=10, batch_size=512, random_state=SEED).fit(matrix)
    elif method == "gmm":
        model = GaussianMixture(n_components=value, covariance_type="full", n_init=2,
                                max_iter=180, reg_covar=1e-5, random_state=SEED).fit(matrix)
    else:
        eps = float(np.quantile(distances, value))
        model = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, algorithm="ball_tree").fit(matrix)
    return model, eps, perf_counter() - start


def predictor(method, model):
    if method != "dbscan":
        return model.predict
    if not len(model.core_sample_indices_):
        return lambda matrix: np.full(len(matrix), -1, dtype=int)
    nearest = NearestNeighbors(n_neighbors=1).fit(model.components_)
    core_labels = model.labels_[model.core_sample_indices_]

    def assign(matrix):
        distances, indices = nearest.kneighbors(matrix)
        return np.where(distances[:, 0] <= model.eps, core_labels[indices[:, 0]], -1)
    return assign


def metrics(matrix, labels):
    mask = labels >= 0
    assigned = int(mask.sum())
    clusters = len(np.unique(labels[mask]))
    coverage = assigned / len(labels)
    if not 2 <= clusters < assigned:
        return {"clusters": clusters, "coverage": coverage, "silhouette": None,
                "coverage_adjusted_silhouette": None, "davies_bouldin": None}
    silhouette = float(silhouette_samples(matrix[mask], labels[mask]).mean())
    # Report raw separation and a score that reduces the benefit of rejecting points.
    return {"clusters": clusters, "coverage": coverage, "silhouette": silhouette,
            "coverage_adjusted_silhouette": float(silhouette - (1 - coverage)),
            "davies_bouldin": float(davies_bouldin_score(matrix[mask], labels[mask]))}


def choose(candidates):
    eligible = [row for row in candidates if row["validation"]["coverage"] >= MIN_COVERAGE
                and row["validation"]["coverage_adjusted_silhouette"] is not None and row["converged"]]
    if not eligible:
        return None
    return max(eligible, key=lambda row: (row["validation"]["coverage_adjusted_silhouette"],
                                          -row["validation"]["davies_bouldin"]))


def core_distances(matrix):
    # Passing matrix explicitly includes the query itself, as DBSCAN min_samples does.
    return NearestNeighbors(n_neighbors=MIN_SAMPLES, algorithm="ball_tree").fit(matrix).kneighbors(matrix)[0][:, -1]


def measure_candidate(method, value, data, reference, train_index, distances):
    model, eps, seconds = fit_model(method, value, data["train"], distances)
    predict = predictor(method, model)
    train_labels = predict(data["train"][train_index])
    val_labels = predict(data["validation"])
    row = {
        "method": method, "parameter": value, "eps": eps, "fit_seconds": seconds,
        "train": metrics(reference["train"][train_index], train_labels),
        "validation": metrics(reference["validation"], val_labels),
        "converged": bool(getattr(model, "converged_", True)),
        "inertia": float(model.inertia_) if method in ("kmeans", "minibatch") else None,
        "bic": float(model.bic(data["train"])) if method == "gmm" else None,
    }
    return row


def test_selected(row, data, raw, distances, projection):
    method = row["method"]
    model, _, _ = fit_model(method, row["parameter"], data["train"], distances)
    predict = predictor(method, model)
    train_labels = predict(data["train"])
    labels = predict(data["test"])
    result = {"method": method, "parameter": row["parameter"], **metrics(data["test"], labels)}
    representatives = []
    for label in np.unique(train_labels[train_labels >= 0]):
        members = np.flatnonzero(train_labels == label)
        points = data["train"][members]
        center = points.mean(axis=0)
        example = members[np.argmin(np.square(points - center).sum(axis=1))]
        representatives.append({"cluster": int(label), "train_count": len(members),
                                "state": raw["train"][STATE][example].tolist(),
                                "action": raw["train"][ACTION][example].tolist()})
    for _ in range(10):
        predict(data["test"][:1])
    timings = []
    for sample in data["test"][:200]:
        start = perf_counter()
        predict(sample[None, :])
        timings.append((perf_counter() - start) * 1000)
    result["predict_p50_p95_ms"] = np.percentile(timings, [50, 95]).tolist()
    result["representatives"] = representatives
    if hasattr(model, "cluster_centers_"):
        centers = model.cluster_centers_
    elif method == "gmm":
        centers = model.means_
    else:
        centers = None
    if centers is not None:
        train_distance = np.linalg.norm(data["train"] - centers[train_labels], axis=1)
        test_distance = np.linalg.norm(data["test"] - centers[labels], axis=1)
        cutoff = float(np.quantile(train_distance, 0.99))
        result["distance_flags"] = {"train_p99_threshold": cutoff, "test_count": int((test_distance > cutoff).sum()),
                                    "test_total": len(labels)}
    else:
        result["distance_flags"] = {"test_unassigned": int((labels == -1).sum()), "test_total": len(labels)}
    return result, projection, labels


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    root, frozen, params, info = read_input()
    raw = sample_frames(root, frozen)
    print("Frozen split verified, sampled frames:", {k: len(v[STATE]) for k, v in raw.items()}, flush=True)
    state = {k: (v[STATE] - params["input_mean"]) / params["input_scale"] for k, v in raw.items()}
    latent = {k: (v - params["pca_mean"]) @ params["components"][:int(params["selected_k"])].T
              for k, v in state.items()}
    scaler = StandardScaler().fit(raw["train"][ACTION])
    action = {k: scaler.transform(v[ACTION]) for k, v in raw.items()}
    action_axes = np.linalg.svd(action["train"], full_matrices=False)[2][:2]
    projection = {"state6": latent["test"][:, :2], "action6": action["test"] @ action_axes.T}
    index = np.random.default_rng(SEED).choice(len(state["train"]), len(state["validation"]), replace=False)
    results, final, previews = {}, {}, {}
    with threadpool_limits(limits=2):
        for name, data in (("state6", state), ("action6", action)):
            distances = core_distances(data["train"])
            candidates = []
            for method in METHODS:
                grid = EPS_QUANTILES if method == "dbscan" else K_VALUES
                for value in grid:
                    candidates.append(measure_candidate(method, value, data, data, index, distances))
            results[name] = candidates
            selected = choose(candidates)
            if selected is None:
                raise ValueError(f"No eligible clustering candidate for {name}")
            print(name, "locked selection:", selected, flush=True)
            final[name], points, labels = test_selected(selected, data, raw, distances, projection[name])
            previews[name] = (points, labels)
        # Reuse each family's best state6 configuration for a paired validation ablation.
        distances = core_distances(latent["train"])
        results["state5_ablation"] = []
        for method in METHODS:
            old = choose([row for row in results["state6"] if row["method"] == method])
            if old is not None:
                paired = measure_candidate(method, old["parameter"], latent, state, index, distances)
                results["state5_ablation"].append(paired)

    summary = {
        "split_sha256": SPLIT_HASH, "source_sha256": globals().get("SUBMITTED_SOURCE_SHA256") or digest(Path(__file__)),
        "joint_names": info["features"][STATE]["names"], "action_names": info["features"][ACTION]["names"],
        "sample_counts": {k: len(v[STATE]) for k, v in raw.items()}, "frames_per_episode_cap": PER_EPISODE,
        "seed": SEED, "min_validation_coverage": MIN_COVERAGE, "dbscan_min_samples": MIN_SAMPLES,
        "scikit_learn": sklearn.__version__, "results": results, "test": final,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "seconds": perf_counter() - start,
    }
    (OUT / "clustering_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (OUT / "clustering_validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        metric_names = list(results["state6"][0]["validation"])
        writer.writerow(["representation", "method", "parameter", "eps", "fit_seconds", "inertia", "bic",
                         "converged", *metric_names])
        for name, candidates in results.items():
            for row in candidates:
                writer.writerow([name, *[row[key] for key in ("method", "parameter", "eps", "fit_seconds",
                                                             "inertia", "bic", "converged")],
                                 *[row["validation"][key] for key in metric_names]])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for i, name in enumerate(("state6", "action6")):
        ax = axes[0, i]
        for method in ("kmeans", "minibatch"):
            rows = [r for r in results[name] if r["method"] == method]
            ax.plot([r["parameter"] for r in rows], [r["inertia"] for r in rows], "o-", label=method)
        ax.set(title=f"{name} / Train elbow", xlabel="Clusters", ylabel="Inertia")
        ax.legend()
        points, labels = previews[name]
        axes[1, i].scatter(*points.T, c=labels, cmap="tab20", s=6, alpha=.55)
        axes[1, i].set(title=f"{name} / held-out labels", xlabel="Projection 1", ylabel="Projection 2")
    fig.savefig(OUT / "clustering.png", dpi=150)
    print("Clustering artifacts:", *sorted(path.name for path in OUT.iterdir()), flush=True)


if __name__ == "__main__":
    main()
