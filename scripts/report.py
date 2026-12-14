"""Summarize versioned outputs and same-window quota deltas."""

import argparse
import fcntl
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from common import BUDGET, RESULTS, HarnessError, emit, read_json, run_cli, run_path


def usage(record, after, runtime):
    before = record["quota_before"]
    if not before or not after:
        return None
    old, new = before["GPU"], after["GPU"]
    if old["refresh_at"] != new["refresh_at"] or new["used_hours"] < old["used_hours"]:
        return None
    delta = round(new["used_hours"] - old["used_hours"], 2)
    ratio = None
    bounds = None
    if delta > 0 and runtime and runtime >= BUDGET["calibration_min_seconds"]:
        ratio = round(delta * 3600 / runtime, 3)
        bounds = [round(max(0, delta - 0.01) * 3600 / runtime, 3),
                  round((delta + 0.01) * 3600 / runtime, 3)]
    return {"account_gpu_delta_hours": delta, "account_hours_per_runtime_hour": ratio,
            "rounding_only_ratio_bounds": bounds, "quota_resolution_hours": 0.01,
            "refresh_at": new["refresh_at"]}


def error_kind(log):
    patterns = [
        ("CUDA OOM", r"CUDA out of memory|torch\.OutOfMemoryError"),
        ("non-finite loss or gradients", r"non.finite (?:loss|gradient)|FloatingPointError"),
        ("dataset integrity", r"dataset (?:manifest|integrity)|checksum mismatch|ArrowInvalid|Parquet magic"),
        ("timeout", r"timed out|^TimeoutExpired:|^TimeoutError:|DEADLINE_EXCEEDED"),
        ("storage", r"insufficient (?:scratch|disk)|no space left|storage limit"),
        ("dependency or EGL", r"ModuleNotFoundError|ImportError|EGL.*(?:error|fail)|GLAD|ensurepip"),
        ("authentication or permissions", r"401 Client Error|403 Client Error|Kaggle Secret"),
    ]
    return next((name for name, pattern in patterns if re.search(pattern, log, re.I)), None)



def failure_signature(log):
    try:
        events = json.loads(log.strip())
        if isinstance(events, list):
            log = "".join(event.get("data", "") for event in events if isinstance(event, dict))
    except ValueError:
        pass
    if "ensurepip" in log:
        return "python-environment:ensurepip"
    conflict = re.search(r"ImportError: cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)", log)
    if conflict:
        return f"python-import-conflict:{conflict.group(2)}.{conflict.group(1)}"
    missing = re.search(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)", log)
    if missing:
        return f"python-dependency:{missing.group(1)}"
    for name, pattern in (
        ("python-dependency:unavailable-wheel", r"No matching distribution found"),
        ("python-environment:pip-target", r"externally-managed-environment|unknown option.*--python"),
        ("upstream-network", r"ReadTimeout|ConnectTimeout|ConnectionError|[45][0-9][0-9] Server Error"),
        ("dataset-integrity", r"checksum mismatch|Dataset integrity|Dataset manifest"),
        ("storage-capacity", r"no space left|storage limit"),
    ):
        if re.search(pattern, log, re.I):
            return name
    return None


def make_report(record, directory, state, failure, log, quota_after):
    def data(name):
        path = directory / f"{name}.json"
        return read_json(path) if path.exists() else {}

    metrics = data("metrics")
    runtime = data("runtime").get("runtime_seconds")
    dataset = data("dataset-manifest")
    checkpoint = data("checkpoint")
    success = state == "COMPLETE" and (bool(dataset) if record["kind"] == "dataset_sync"
                                       else metrics.get("status") == "pass")
    paused = state == "COMPLETE" and metrics.get("status") == "paused"
    terminal = "cancelled" if state == "CANCEL_ACKNOWLEDGED" else "unclassified failure"
    if state == "COMPLETE":
        terminal = "missing expected outputs"
    return {
        "run_id": record["run_id"], "kind": record["kind"], "profile": record["profile"],
        "kernel": record["versioned_kernel"], "accelerator": record["accelerator"],
        "state": state, "success": success, "paused": paused,
        "failure_reason": None if success or paused else error_kind((failure or "") + "\n" + log) or terminal,
        "failure_signature": failure_signature(log) if state == "ERROR" else None,
        "repair": record.get("repair"), "retry_of": record.get("retry_of"),
        "runtime_seconds": runtime, "estimated_seconds": record["expected_seconds"],
        "quota_before": record["quota_before"], "quota_after": quota_after,
        "quota_measurement": usage(record, quota_after, runtime),
        "checkpoint": checkpoint or None, "metrics": metrics or None,
        "evaluation": data("evaluation") or None,
        "dataset": {key: dataset[key] for key in ("repo_id", "revision", "total_bytes")} if dataset else None,
    }


def update_experiment_index(results):
    root = results.parent
    path = root / "EXPERIMENTS.md"
    if not path.is_file():
        return
    marker = "<!-- kaggle-run-index -->"
    with (results / ".report-index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reports = [read_json(file) for file in sorted(results.glob("*/report.json"))]
        rows = ["| 실행 ID | Kaggle 버전 | 상태 | 런타임(초) | GPU 할당량 차이(h) | 실패 원인 |",
                "|---|---|---|---:|---:|---|"]
        for report in reports:
            measurement = report.get("quota_measurement") or {}
            cells = (report["run_id"], report["kernel"], report["state"], report["runtime_seconds"],
                     measurement.get("account_gpu_delta_hours"), report.get("failure_signature") or report.get("failure_reason"))
            rows.append("| " + " | ".join("—" if value is None else str(value).replace("|", "\\|")
                                          for value in cells) + " |")
        current = path.read_text().split(marker, 1)[0].rstrip()
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as output:
            try:
                output.write(current + "\n\n" + marker + "\n## 수집된 Kaggle 실행\n\n" + "\n".join(rows) + "\n")
                output.flush()
                Path(output.name).replace(path)
            finally:
                Path(output.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs="?")
    args = parser.parse_args()
    if args.run_id:
        run_path(args.run_id)
        path = RESULTS / args.run_id / "report.json"
        if not path.is_file():
            raise HarnessError(f"No collected report for {args.run_id}.")
        emit(read_json(path))
    else:
        reports = [read_json(path) for path in sorted(RESULTS.glob("*/report.json"))]
        emit({
            "local_smoke": [read_json(path) for path in sorted(RESULTS.glob("local/*/metrics.json"))],
            "runs": reports,
        })


if __name__ == "__main__":
    run_cli(main)
