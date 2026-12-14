"""Phase 1. Fit and evaluate linear joint-state compression on Kaggle CPU."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATASET = "geekdele/so101-bench-real-sample"
INPUT = Path("/kaggle/input")
DEFAULT_ROOT = INPUT / "datasets" / DATASET / "so101_bench_sample"
STATE = "observation.state"
EPISODE = "episode_index"
SPLITS = ("train", "validation", "test")
EXPECTED = {
    "train": (3493, 1974306, 34),
    "validation": (437, 250168, 5),
    "test": (437, 241469, 4),
}
BASELINE_NOTEBOOK = "geekdele/so101-robot-learning/4"
NOTEBOOK_SHA256 = "715e161d7a9fd385649cd89cd2e392fbb2ac11c8848ac8babe81aabd916d1e91"
SEED = 42
DIM = 6
TARGET_VARIANCE = 0.95
TARGET_VALIDATION_RMSE = 0.25


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def resolve_root(root):
    if (root / "meta/info.json").is_file():
        return root
    # Kaggle also exposes dataset sources without the owner/datasets directories.
    alternate = INPUT / "so101-bench-real-sample/so101_bench_sample"
    if root == DEFAULT_ROOT and (alternate / "meta/info.json").is_file():
        return alternate
    raise FileNotFoundError(f"LeRobot metadata not found under {root}")


def read_states(data_files):
    states, episode_ids = [], []
    for path in data_files:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=65_536, columns=[EPISODE, STATE]):
                ids, vectors = batch.column(0), batch.column(1)
                values = pc.list_flatten(vectors)
                if (ids.null_count or vectors.null_count or values.null_count
                        or not np.all(pc.list_value_length(vectors).to_numpy() == DIM)):
                    raise ValueError(f"Invalid episode index or {DIM}-element state in {path.name}")
                matrix = values.to_numpy().reshape(-1, DIM)
                if not np.isfinite(matrix).all():
                    raise ValueError(f"Nonfinite state in {path.name}")
                states.append(matrix)
                episode_ids.append(ids.to_numpy())
    return np.concatenate(states), np.concatenate(episode_ids)


def find_video_candidates(root, metadata_files, info, episode_ids):
    cameras = sorted(key for key, feature in info["features"].items() if feature["dtype"] == "video")
    if len(cameras) != 2:
        raise ValueError(f"Expected two camera streams, found {cameras}")
    columns = [f"videos/{key}/{part}_index" for key in cameras for part in ("chunk", "file")]
    available, seen, candidates, path_exists = set(episode_ids.tolist()), set(), [], {}
    for path in metadata_files:
        rows = pq.read_table(path, columns=[EPISODE, *columns]).to_pylist()
        for row in rows:
            ep = row[EPISODE]
            if ep not in available:
                continue
            if ep in seen:
                raise ValueError(f"Duplicate episode metadata for {ep}")
            seen.add(ep)
            if any(row[column] is None for column in columns):
                continue
            paths = [
                info["video_path"].format(
                    video_key=key,
                    chunk_index=int(row[f"videos/{key}/chunk_index"]),
                    file_index=int(row[f"videos/{key}/file_index"]),
                )
                for key in cameras
            ]
            for relative in paths:
                if relative not in path_exists:
                    path_exists[relative] = (root / relative).is_file()
            if all(path_exists[relative] for relative in paths):
                candidates.append(ep)
    if seen != available:
        raise ValueError("Frame episodes are missing from episode metadata")
    return np.asarray(candidates, dtype=episode_ids.dtype), cameras


def resolve_split(episode_ids, frame_counts, valid_ids, hashes, saved_path):
    if saved_path:
        saved = json.loads(saved_path.read_text())
        if saved["input_hashes"] != hashes or saved["source_notebook"] != BASELINE_NOTEBOOK:
            raise ValueError("Saved split provenance does not match the mounted input")
        groups = [np.asarray(saved["episode_ids"][name]) for name in SPLITS]
    else:
        # Exact stratification, sort order and seeds from Kaggle notebook v4 cell 35.
        train_ids, temp_ids = train_test_split(
            episode_ids, test_size=0.2, random_state=SEED, stratify=np.isin(episode_ids, valid_ids)
        )
        validation_ids, test_ids = train_test_split(
            temp_ids, test_size=0.5, random_state=SEED, stratify=np.isin(temp_ids, valid_ids)
        )
        groups = [train_ids, validation_ids, test_ids]

    if not np.array_equal(np.sort(np.concatenate(groups)), episode_ids):
        raise ValueError("Split episode IDs overlap, are missing, or are outside the dataset")

    counts = {}
    for name, ids in zip(SPLITS, groups, strict=True):
        counts[name] = (
            len(ids),
            int(frame_counts[np.searchsorted(episode_ids, ids)].sum()),
            int(np.isin(ids, valid_ids).sum()),
        )
    print("Split counts (episodes, frames, video candidates):", counts, flush=True)
    if counts != EXPECTED:
        raise ValueError(f"Split counts differ from the prior EDA: {counts}")
    return {
        "source_notebook": BASELINE_NOTEBOOK,
        "source_notebook_sha256": NOTEBOOK_SHA256,
        "source_cell": 35,
        "seed": SEED,
        "input_hashes": hashes,
        "counts": {name: dict(zip(("episodes", "frames", "video_candidates"), counts[name]))
                   for name in SPLITS},
        "episode_ids": {name: np.sort(ids).tolist()
                        for name, ids in zip(SPLITS, groups, strict=True)},
    }


def metric_rows(matrix, split, scaler, model, raw_model, axis_order, dims, methods):
    rows = []
    for method in methods:
        for k in dims:
            squared = np.zeros(DIM)
            for start in range(0, len(matrix), 65_536):
                block = matrix[start:start + 65_536]
                if method == "mean_pose":
                    error = block - scaler.mean_
                elif method == "joint_subset":
                    error = block - scaler.mean_
                    error[:, axis_order[:k]] = 0
                elif method == "pca_raw":
                    components = raw_model.components_[:k]
                    centered = block - raw_model.mean_
                    error = centered - (centered @ components.T) @ components
                else:
                    standardized = scaler.transform(block)
                    components = model.components_[:k]
                    centered = standardized - model.mean_
                    error = (centered - (centered @ components.T) @ components) * scaler.scale_
                squared += np.square(error).sum(axis=0)
            raw_mse = squared / len(matrix)
            rows.append({
                "split": split,
                "method": method,
                "k": k,
                "standardized_rmse": float(np.sqrt(np.mean(raw_mse / scaler.scale_**2))),
                "joint_rmse": np.sqrt(raw_mse).tolist(),
            })
    return rows


def describe(matrix):
    return {name: function(matrix, axis=0).tolist()
            for name, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max))}


def plot(output, model, train_scores, labels, metrics, chosen):
    dimensions = np.arange(1, DIM + 1)
    ratios = model.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    axes[0].bar(dimensions, ratios, label="Individual")
    axes[0].plot(dimensions, ratios.cumsum(), "o-", color="tab:orange", label="Cumulative")
    axes[0].axhline(TARGET_VARIANCE, linestyle=":", color="gray", label="95% target")
    axes[0].set(xlabel="Component", ylabel="Explained variance ratio", xticks=dimensions, ylim=(0, 1.05))
    axes[0].legend()
    image = axes[1].imshow(model.components_.T, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    axes[1].set(xticks=np.arange(DIM), xticklabels=[f"PC{k}" for k in dimensions],
                yticks=np.arange(DIM), yticklabels=labels, title="Eigenvector coefficients")
    fig.colorbar(image, ax=axes[1])
    fig.savefig(output / "variance_and_loadings.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(11, 5), layout="constrained")
    ax = fig.add_subplot(121)
    ax.scatter(*train_scores[:, :2].T, s=4, alpha=0.25)
    ax.set(xlabel="PC1", ylabel="PC2", title="Train frame sample")
    ax = fig.add_subplot(122, projection="3d")
    ax.scatter(*train_scores[:, :3].T, s=3, alpha=0.25)
    ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3", title="Train frame sample")
    fig.savefig(output / "train_projection.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, split, style in (("pca_scaled", "train", "o--"), ("pca_scaled", "validation", "o-"),
                                 ("pca_raw", "validation", "s-"), ("joint_subset", "validation", "^-")):
        rows = [row for row in metrics if row["method"] == method and row["split"] == split]
        ax.plot([row["k"] for row in rows], [row["standardized_rmse"] for row in rows],
                style, label=f"{method} / {split}")
    mean = next(row for row in metrics if row["method"] == "mean_pose" and row["split"] == "validation")
    ax.axhline(mean["standardized_rmse"], color="gray", linestyle=":", label="Mean pose / validation")
    ax.axhline(TARGET_VALIDATION_RMSE, color="tab:red", linestyle=":", label="Validation target")
    ax.axvline(chosen, color="black", alpha=0.35, label=f"Selected k = {chosen}")
    ax.set(xlabel="Retained dimensions", ylabel="Standardized RMSE", xticks=dimensions)
    ax.legend()
    fig.savefig(output / "reconstruction.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-file", type=Path, help="Frozen split manifest from the first verified run")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/phase01"))
    args = parser.parse_args()

    start = perf_counter()
    root = resolve_root(args.root)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    data_files = sorted((root / "data").rglob("*.parquet"))
    metadata_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not data_files or not metadata_files or info["codebase_version"] != "v3.0" or info["fps"] != 30:
        raise ValueError("Expected a 30 Hz LeRobot v3.0 dataset with frame and episode Parquet data")
    feature = info["features"][STATE]
    labels = feature["names"]
    if feature["shape"] != [DIM] or len(labels) != DIM:
        raise ValueError("Unexpected joint-state feature metadata")

    hashes = {str(path.relative_to(root)): digest(path) for path in [info_path, *data_files, *metadata_files]}
    print("Reading mounted frame and episode Parquet fields.", flush=True)
    states, frame_episode = read_states(data_files)
    ids, frame_counts = np.unique(frame_episode, return_counts=True)
    video_candidates, cameras = find_video_candidates(root, metadata_files, info, ids)
    manifest = resolve_split(ids, frame_counts, video_candidates, hashes, args.split_file)
    save_json(output / "episode_split.json", manifest)
    load_seconds = perf_counter() - start

    train = states[np.isin(frame_episode, manifest["episode_ids"]["train"])].astype(np.float64)
    validation = states[np.isin(frame_episode, manifest["episode_ids"]["validation"])].astype(np.float64)
    if not np.any(np.var(train, axis=0) > 0):
        raise ValueError("All train joints are constant")
    with threadpool_limits(limits=2):
        start_fit = perf_counter()
        scaler = StandardScaler().fit(train)
        standardized_train = scaler.transform(train)
        model = PCA(n_components=DIM, svd_solver="covariance_eigh").fit(standardized_train)
        fit_seconds = perf_counter() - start_fit
        start_raw = perf_counter()
        raw_model = PCA(n_components=DIM, svd_solver="covariance_eigh").fit(train)
        raw_fit_seconds = perf_counter() - start_raw
        axis_order = np.argsort(-scaler.var_, kind="stable")

        methods = ("pca_scaled", "pca_raw", "joint_subset")
        metrics = []
        for name, matrix in (("train", train), ("validation", validation)):
            metrics.extend(metric_rows(matrix, name, scaler, model, raw_model, axis_order, range(1, DIM + 1), methods))
            metrics.extend(metric_rows(matrix, name, scaler, model, raw_model, axis_order, (0,), ("mean_pose",)))
        cumulative = model.explained_variance_ratio_.cumsum()
        eligible = [
            row["k"] for row in metrics
            if row["split"] == "validation" and row["method"] == "pca_scaled"
            and cumulative[row["k"] - 1] >= TARGET_VARIANCE
            and row["standardized_rmse"] <= TARGET_VALIDATION_RMSE
        ]
        if not eligible:
            raise ValueError("Full-rank reconstruction failed the prespecified criteria")
        chosen = min(eligible)
        print(f"Locked k={chosen} using Train and Validation. Evaluating Test.", flush=True)
        test = states[np.isin(frame_episode, manifest["episode_ids"]["test"])].astype(np.float64)
        metrics.extend(metric_rows(test, "test", scaler, model, raw_model, axis_order, (chosen,),
                                   ("pca_scaled", "joint_subset")))
        metrics.extend(metric_rows(test, "test", scaler, model, raw_model, axis_order, (0,), ("mean_pose",)))

        means = {row["split"]: row["standardized_rmse"] for row in metrics if row["method"] == "mean_pose"}
        for row in metrics:
            baseline = means[row["split"]]
            row["improvement_over_mean_pct"] = 100 * (baseline - row["standardized_rmse"]) / baseline if baseline else None

        sample = np.random.default_rng(SEED).choice(len(train), min(3500, len(train)), replace=False)
        train_scores = model.transform(standardized_train[sample])
        for _ in range(30):
            model.transform(scaler.transform(train[:1]))
        timings = []
        for _ in range(300):
            start_call = perf_counter()
            model.transform(scaler.transform(train[:1]))[:, :chosen]
            timings.append((perf_counter() - start_call) * 1000)

    plot(output, model, train_scores, labels, metrics, chosen)
    with (output / "reconstruction.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "method", "k", "standardized_rmse", "improvement_over_mean_pct",
                         *[f"rmse_{label}" for label in labels]])
        for row in metrics:
            writer.writerow([row[key] for key in ("split", "method", "k", "standardized_rmse",
                                                   "improvement_over_mean_pct")] + row["joint_rmse"])
    np.savez(output / "pca_parameters.npz", joint_names=labels, input_mean=scaler.mean_,
             input_scale=scaler.scale_, pca_mean=model.mean_, components=model.components_,
             explained_variance_ratio=model.explained_variance_ratio_, selected_k=chosen)
    report = {
        "dataset": DATASET, "root": str(root), "source_notebook": BASELINE_NOTEBOOK,
        "source_sha256": digest(Path(__file__)),
        "split_sha256": digest(output / "episode_split.json"),
        "input_hashes": hashes, "split_counts": manifest["counts"], "cameras": cameras,
        "joint_names": labels, "input_dtype": str(states.dtype),
        "train_raw": describe(train), "train_standardized": describe(standardized_train),
        "validation_standardized": describe(scaler.transform(validation)),
        "explained_variance": model.explained_variance_.tolist(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "raw_pca_explained_variance_ratio": raw_model.explained_variance_ratio_.tolist(),
        "components": model.components_.tolist(), "joint_subset_order": [labels[i] for i in axis_order],
        "selected_k": chosen, "selection": {"min_train_variance": TARGET_VARIANCE,
                                            "max_validation_standardized_rmse": TARGET_VALIDATION_RMSE},
        "metrics": metrics, "resources": {
            "split_and_load_seconds": load_seconds, "scaler_and_pca_fit_seconds": fit_seconds,
            "raw_pca_fit_seconds": raw_fit_seconds,
            "single_frame_encode_ms_p50_p95": np.percentile(timings, [50, 95]).tolist(),
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "total_seconds": perf_counter() - start, "blas_threads": 2,
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pyarrow": pa.__version__, "scikit_learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    save_json(output / "pca_summary.json", report)
    print("PCA artifacts:", *sorted(path.name for path in output.iterdir()), flush=True)


if __name__ == "__main__":
    main()
