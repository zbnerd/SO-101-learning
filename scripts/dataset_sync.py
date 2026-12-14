"""Prepare a CPU-only Kaggle batch to publish a pinned LeRobot dataset."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from collect import download_small
from common import BUDGET, EXPERIMENTS, HarnessError, WorkerStatus, emit, read_json, run_cli, sha_file, worker
from dataset_registry import entry, verification_path
from submit import execution_args, submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--create", action="store_true",
                        help="Create and run the private CPU publisher if it is absent from the owned catalogue.")
    execution_args(parser)
    args = parser.parse_args()
    dataset = entry(args.name)
    storage = dataset["storage"]
    if storage["kind"] != "notebook_output" or not 1 <= args.attempt <= 99:
        raise HarnessError("CPU sync requires notebook_output and an attempt from 1 to 99.")
    verified = verification_path(args.name)
    if verified.exists():
        saved = read_json(verified)
        if saved["revision"] == dataset["revision"] and saved["storage"] == storage:
            if worker(storage["source"])[0] != WorkerStatus.COMPLETE:
                raise HarnessError("Current CPU publisher output cannot be verified.")
            with TemporaryDirectory(prefix="so101-reuse-") as directory:
                path = Path(directory)
                name = "dataset-manifest.json"
                if (name not in download_small(storage["source"], {name}, path)
                        or sha_file(path / name) != saved["manifest_sha256"]):
                    raise HarnessError("Current publisher output changed. Check dataset versions and re-verify.")
            emit({"action": "reuse", "registered": saved})
            return

    prefix = f"data-{args.name}-{dataset['revision'][:10]}-"
    for path in sorted(EXPERIMENTS.glob(f"{prefix}*/receipt.json")):
        previous = read_json(path)
        if previous.get("versioned_kernel"):
            state, _ = worker(previous["versioned_kernel"])
            if state.value == "COMPLETE":
                emit({"action": "verify-existing", "kernel": previous["versioned_kernel"]})
                return
            if state.active:
                raise HarnessError(f"{previous['versioned_kernel']} is {state.value}.")
    config = {
        "kind": "dataset_sync", "profile": "dataset_sync", "run_id": f"{prefix}{args.attempt:02}",
        "timeout_seconds": BUDGET["timeouts_seconds"]["dataset_sync"],
        "dataset": {key: dataset[key] for key in ("repo_id", "revision", "license", "max_bytes")}
                   | {"name": args.name},
    }
    submit(config, args.approve, args.interactive_clear, cpu_storage=storage, create_notebook=args.create,
           retry_repair=args.retry_fixed, execute=args.execute)


if __name__ == "__main__":
    run_cli(main)
