"""Aggregate per-episode JSONL emitted by a policy rollout."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def rate(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return {"value": None, "observed_episodes": 0}
    if any(type(value) is not bool for value in values):
        raise ValueError(f"{key} must be boolean or null")
    n = len(values)
    p = sum(values) / n
    z = 1.96
    center = p + z**2 / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    denominator = 1 + z**2 / n
    return {"value": p, "observed_episodes": n,
            "wilson_95": [max(0, (center - radius) / denominator), min(1, (center + radius) / denominator)]}


def summary(rows):
    durations = [row["duration_s"] for row in rows if row.get("duration_s") is not None]
    latencies = sorted(value for row in rows for value in row.get("inference_ms", []))
    if any(not math.isfinite(value) or value < 0 for value in [*durations, *latencies]):
        raise ValueError("Timing measurements must be finite and nonnegative")
    return {
        "episodes": len(rows),
        "task_success_rate": rate(rows, "task_success"),
        "grasp_success_rate": rate(rows, "grasp_success"),
        "collision_rate": rate(rows, "collision"),
        "episode_duration_mean_s": mean(durations) if durations else None,
        "inference_latency_p50_ms": median(latencies) if latencies else None,
        "inference_latency_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
        "inference_samples": len(latencies),
    }


def aggregate(rows):
    by_scenario = {}
    identifiers = set()
    for row in rows:
        uid = row["scenario"], row["seed"], row["episode"]
        if uid in identifiers:
            raise ValueError(f"Duplicate rollout ID: {uid}")
        identifiers.add(uid)
        by_scenario.setdefault(row["scenario"], []).append(row)
    return {"overall": summary(rows), "scenarios": {name: summary(items) for name, items in by_scenario.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.episodes.read_text().splitlines() if line.strip()]
    print(json.dumps(aggregate(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
