"""Phase 4. Fit Persistence and action-history linear dynamics on Kaggle CPU."""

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
from threadpoolctl import threadpool_limits

from phase02_clustering import ACTION, SEED, SPLIT_HASH, STATE, digest, read_input

OUTPUT = Path("/kaggle/working/phase04")
HISTORIES = (0, 1, 4, 8)
MAX_HISTORY = max(HISTORIES)
ROLLOUT = 30
ROLLOUTS_PER_EPISODE = 5
RIDGE = 0.1
BATCH = 32768


def frames(root):
    columns = ["episode_index", "frame_index", STATE, ACTION]
    chunks = {name: [] for name in columns}
    for path in sorted((root / "data").rglob("*.parquet")):
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=65_536, columns=columns):
                for i, name in enumerate(columns):
                    column = batch.column(i)
                    if column.null_count:
                        raise ValueError(f"Null {name} in {path}")
                    if name in (STATE, ACTION):
                        if not np.all(pc.list_value_length(column).to_numpy() == 6):
                            raise ValueError(f"Unexpected shape for {name}")
                        flat = pc.list_flatten(column)
                        if flat.null_count:
                            raise ValueError(f"Null value in {name}")
                        values = flat.to_numpy().reshape(-1, 6)
                        if not np.isfinite(values).all():
                            raise ValueError(f"Nonfinite value in {name}")
                    else:
                        values = column.to_numpy()
                    chunks[name].append(values)
    merged = {name: np.concatenate(parts) for name, parts in chunks.items()}
    order = np.lexsort((merged["frame_index"], merged["episode_index"]))
    return [merged[name][order] for name in columns]


def selection(episodes, frame_ids, split):
    boundaries = np.flatnonzero(np.diff(episodes)) + 1
    ends = np.r_[boundaries, len(episodes)]
    begins = np.r_[0, boundaries]
    by_episode = {int(episodes[start]): (start, end) for start, end in zip(begins, ends, strict=True)}
    for start, end in by_episode.values():
        if not np.all(np.diff(frame_ids[start:end]) == 1):
            raise ValueError(f"Noncontiguous frame indices in episode {episodes[start]}")
    rng = np.random.default_rng(SEED)
    result = {}
    for name, ids in split["episode_ids"].items():
        one_step, rollout = [], []
        for ep in ids:
            start, end = by_episode[ep]
            first = start + MAX_HISTORY
            if first < end - 1:
                one_step.append(np.arange(first, end - 1))
            if first < end - ROLLOUT:
                eligible = end - ROLLOUT - first
                rollout.append(first + rng.choice(eligible, min(eligible, ROLLOUTS_PER_EPISODE), replace=False))
        if not one_step or not rollout:
            raise ValueError(f"No eligible windows in {name}")
        result[name] = {"one_step": np.concatenate(one_step), "rollout": np.concatenate(rollout),
                        "rollout_episodes": len(rollout)}
    return result


def design(current, actions, rows, past):
    return np.column_stack((current, *(actions[rows - lag] for lag in range(past + 1)), np.ones(len(rows))))


def fit_linear(states, actions, indices):
    width = 6 * (MAX_HISTORY + 2) + 1
    gram, cross = np.zeros((width, width)), np.zeros((width, 6))
    for start in range(0, len(indices), BATCH):
        rows = indices[start:start + BATCH]
        x = design(states[rows], actions, rows, MAX_HISTORY)
        target = states[rows + 1] - states[rows]
        gram += x.T @ x
        cross += x.T @ target
    models = {}
    for past in HISTORIES:
        cols = np.r_[np.arange(6 * (past + 2)), width - 1]
        penalty = np.eye(len(cols)) * RIDGE
        penalty[-1, -1] = 0
        models[str(past)] = np.linalg.solve(gram[np.ix_(cols, cols)] + penalty, cross[cols])
    return models


def predict(current, actions, indices, past, weights):
    if weights is None:
        return current
    return current + design(current, actions, indices, past) @ weights


def summarize(absolute, squared, count, original_scale):
    return {"standardized_mae": float(np.mean(absolute / count)),
            "standardized_rmse": float(np.sqrt(np.mean(squared / count))),
            "joint_raw_rmse": (np.sqrt(squared / count) * original_scale).tolist()}


def evaluate(states, actions, indices, key, weights, scale):
    past = 0 if weights is None else int(key)
    one = indices["one_step"]
    absolute, squared = np.zeros(6), np.zeros(6)
    for start in range(0, len(one), BATCH):
        rows = one[start:start + BATCH]
        error = predict(states[rows], actions, rows, past, weights) - states[rows + 1]
        absolute += np.abs(error).sum(axis=0)
        squared += np.square(error).sum(axis=0)
    starts = indices["rollout"]
    current = states[starts]
    horizons = []
    for step in range(1, ROLLOUT + 1):
        current = predict(current, actions, starts + step - 1, past, weights)
        error = current - states[starts + step]
        horizons.append({"step": step, **summarize(np.abs(error).sum(axis=0), np.square(error).sum(axis=0),
                                                   len(starts), scale)})
    return {"one_step": summarize(absolute, squared, len(one), scale), "rollout": horizons}


def benchmark(states, actions, rows, selected, weights):
    times = []
    for row in rows[:230]:
        row = np.array([row])
        current = states[row]
        start = perf_counter()
        predict(current, actions, row, int(selected), weights)
        times.append((perf_counter() - start) * 1000)
    return np.percentile(times[30:], [50, 95]).tolist()


def main():
    start = perf_counter()
    root, frozen, pca, info = read_input()
    episode_ids, frame_ids, observations, commands = frames(root)
    indices = selection(episode_ids, frame_ids, frozen)
    train_frames = np.isin(episode_ids, frozen["episode_ids"]["train"])
    action_mean = commands[train_frames].mean(axis=0, dtype=np.float64)
    action_std = commands[train_frames].std(axis=0, dtype=np.float64)
    action_scale = np.where(action_std > 0, action_std, 1)
    states = (observations - pca["input_mean"]) / pca["input_scale"]
    actions = (commands - action_mean) / action_scale
    scale = pca["input_scale"]
    with threadpool_limits(limits=2):
        start_fit = perf_counter()
        weights = fit_linear(states, actions, indices["train"]["one_step"])
        fit_seconds = perf_counter() - start_fit
        models = {"persistence": None, **weights}
        validation = {k: evaluate(states, actions, indices["validation"], k, w, scale)
                      for k, w in models.items()}
        selected = min(weights, key=lambda k: validation[k]["rollout"][-1]["standardized_rmse"])
        print(f"Locked past-action history {selected} by Validation step-30 RMSE", flush=True)
        train = {k: evaluate(states, actions, indices["train"], k, models[k], scale)
                 for k in dict.fromkeys(("persistence", "0", selected))}
        test = {k: evaluate(states, actions, indices["test"], k, models[k], scale)
                for k in dict.fromkeys(("persistence", "0", selected))}
        latency = benchmark(states, actions, indices["test"]["one_step"], selected, weights[selected])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_sha256": globals().get("SUBMITTED_SOURCE_SHA256") or digest(Path(__file__)),
        "split_sha256": SPLIT_HASH, "inputs": frozen["input_hashes"], "hz": info["fps"],
        "settings": {"histories": HISTORIES, "ridge": RIDGE, "rollouts_per_episode": ROLLOUTS_PER_EPISODE,
                     "seed": SEED, "rollout_horizon": ROLLOUT},
        "windows": {k: {j: len(v[j]) for j in ("one_step", "rollout")} |
                    {"rollout_episodes": v["rollout_episodes"]} for k, v in indices.items()},
        "selected_history": int(selected), "train": train, "validation": validation, "test": test,
        "fit_seconds": fit_seconds, "selected_single_step_ms_p50_p95": latency,
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "total_seconds": perf_counter() - start, "joint_names": pca["joint_names"].tolist(),
    }
    (OUTPUT / "dynamics_summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    np.savez(OUTPUT / "dynamics_linear_parameters.npz", history=int(selected), coefficients=weights[selected],
             state_mean=pca["input_mean"], state_scale=scale, action_mean=action_mean, action_scale=action_scale)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, (split_name, values) in zip(axes, (("Validation", validation), ("Test", test)), strict=True):
        for key, value in values.items():
            ax.plot([row["step"] for row in value["rollout"]],
                    [row["standardized_rmse"] for row in value["rollout"]],
                    label="Persistence" if key == "persistence" else f"Linear, past={key}")
        ax.set(title=f"{split_name} rollout", xlabel="Prediction steps", ylabel="Standardized RMSE")
        ax.legend()
    fig.savefig(OUTPUT / "dynamics_rollout.png", dpi=150)
    plt.close(fig)
    print("Final Test step-30 RMSE:",
          {k: value["rollout"][-1]["standardized_rmse"] for k, value in test.items()}, flush=True)


if __name__ == "__main__":
    main()
