"""Collect allowlisted small artifacts for a versioned Kaggle run and record its result."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from common import BUDGET, RESULTS, HarnessError, WorkerStatus, check_cli, emit, kaggle, now, quota, read_json, receipt, run_cli, worker, write_json
from report import make_report, update_experiment_index

SMALL = {"metrics.json", "runtime.json", "provenance.json", "checkpoint.json",
         "dataset-manifest.json", "training.csv", "evaluation.json", "evaluation.csv"}


def listed_files(target, wanted):
    token = None
    seen = set()
    sizes = {}
    for _ in range(100):
        params = ["kernels", "files", target, "--format", "json", "--page-size", "200"]
        if token:
            params.extend(("--page-token", token))
        output = kaggle(*params)
        prefix = re.match(r"^Next Page Token = (\S+)\n", output)
        rows = json.loads(output[prefix.end():] if prefix else output)
        for row in rows:
            name = row["name"]
            if name in wanted:
                value = row["size"]
                if type(value) is not int or value < 0 or name in sizes:
                    raise HarnessError("Unexpected Kaggle file listing.")
                sizes[name] = value
        if not prefix:
            return sizes
        token = prefix.group(1)
        if token in seen:
            break
        seen.add(token)
    raise HarnessError("Could not finish Kaggle file listing.")


def download_small(target, wanted, directory):
    sizes = listed_files(target, wanted)
    cap = BUDGET["max_download_bytes"]
    if sum(sizes.values()) > cap or shutil.disk_usage(directory).free < cap:
        raise HarnessError("Artifacts would exceed the download or free-space limit.")
    if sizes:
        pattern = r"\A(?:" + "|".join(re.escape(name) for name in sorted(sizes)) + r")\Z"
        kaggle("kernels", "output", target, "-p", str(directory), "--file-pattern", pattern,
               "--page-size", "200", "--quiet", file_limit=cap)
    # Kaggle's files endpoint can describe pointer sizes. Bound the actual downloaded output too.
    total = 0
    for name in sizes:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise HarnessError(f"Missing or empty artifact: {name}")
        total += path.stat().st_size
    if total > cap:
        raise HarnessError("Transferred artifacts exceed the local download limit.")
    return set(sizes)


def redact(log):
    return re.sub(r"(?i)(?:\b(?:hf_|kgat_)[A-Za-z0-9_-]{15,}|"
                  r"\bBearer\s+[A-Za-z0-9._=-]+)", "[redacted]", log)


def fetch_log(target):
    return redact(kaggle("kernels", "logs", target))


def collect(run_id, state=None, failure=None, refresh_quota=False):
    record = receipt(run_id)
    target = record["versioned_kernel"]
    if state is None:
        state, failure = worker(target)
    if not state.terminal:
        raise HarnessError(f"{target} is {state.value}. Collection requires a finished batch.")
    destination = RESULTS / run_id
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return collect_artifacts(record, destination, state, failure, refresh_quota)


def collect_artifacts(record, destination, state, failure, refresh_quota):
    target, run_id = record["versioned_kernel"], record["run_id"]
    previous = destination / "report.json"
    prior = read_json(previous) if previous.exists() else {}
    with TemporaryDirectory(prefix="collect-", dir=destination) as scratch:
        path = Path(scratch)
        try:
            files = download_small(target, SMALL, path)
        except (HarnessError, ValueError, KeyError) as exc:
            if state == WorkerStatus.COMPLETE:
                raise
            files = set()
            print(f"Remote artifacts unavailable ({type(exc).__name__}).")
        if files:
            if "provenance.json" not in files:
                raise HarnessError("Kaggle artifacts are missing run provenance.")
            provenance = read_json(path / "provenance.json")
            if (provenance["bundle_sha256"], provenance["run_id"]) != (record["bundle_sha256"], run_id):
                raise HarnessError("Kaggle artifacts do not match this run's receipt.")
        for name in files:
            (path / name).replace(destination / name)
        if "checkpoint.json" in files:
            pointer_path = destination / "checkpoint.json"
            pointer = read_json(pointer_path)
            if pointer.get("storage") == "notebook_output":
                write_json(pointer_path, {**pointer, "kernel": target})
        slug = record["target"].split("/")[1]
        bundled_log = path / f"{slug}.log"
        try:
            log = redact(bundled_log.read_text(errors="replace")) if bundled_log.exists() else fetch_log(target)
        except HarnessError:
            log = (destination / "run.log").read_text() if (destination / "run.log").exists() else ""
        capped = log.encode()[-BUDGET["max_download_bytes"]:]
        if capped:
            (destination / "run.log").write_text(capped.decode(errors="replace"))

    after = prior.get("quota_after")
    if record["gpu"] and (after is None or refresh_quota):
        try:
            after = quota()
        except HarnessError as exc:
            print(str(exc))
    report = make_report(record, destination, state.value, failure, log, after)
    report["collected_at"] = prior.get("collected_at") or now()
    write_json(destination / "report.json", report)
    update_experiment_index(destination.parent)
    emit(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--refresh-quota", action="store_true")
    args = parser.parse_args()
    check_cli()
    result = collect(args.run_id, refresh_quota=args.refresh_quota)
    return 0 if result["success"] or result["paused"] else 2


if __name__ == "__main__":
    run_cli(main)
