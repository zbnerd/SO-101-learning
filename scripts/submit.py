"""Plan by default. Execute within the standing research policy after current preflight."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import re

from bundle import canonical, package
from common import EXPERIMENTS, RESULTS, HarnessError, emit, kaggle, now, read_json, run_cli, run_path, write_json
from preflight import inspect
from retry import authorize, guard_failed_workload

PUSH_VERSION = re.compile(r"^Kernel version ([1-9][0-9]*) successfully pushed\.", re.M)


def execution_args(parser):
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Preview and perform read-only preflight checks (default).")
    action.add_argument("--approve", metavar="SHA256", help="Submit the exact reviewed plan digest.")
    action.add_argument("--execute", action="store_true",
                        help="Submit using the standing research policy.")
    action.add_argument("--retry-fixed", metavar="REPAIR",
                        help="Submit a bounded retry after diagnosing and repairing a failure.")
    parser.add_argument("--interactive-clear", action="store_true",
                        help="Record independently confirmed Interactive session state.")


def submit(config, approval=None, interactive_clear=False, cpu_storage=None, create_notebook=False, retry_repair=None, execute=False):
    plan, metadata, notebook = package(config, cpu_storage)
    if create_notebook:
        if not cpu_storage and not plan["checkpoint_source"]:
            raise HarnessError("First creation requires a managed CPU dataset job or checkpoint smoke restore.")
        plan["create_notebook"] = True
        plan["approval_sha256"] = sha256(canonical(["create-notebook", plan["approval_sha256"]])).hexdigest()
    if approval is None and retry_repair is None and not execute:
        emit({"mode": "dry-run", **inspect(config, plan, interactive_clear)})
        return

    if approval is not None and approval != plan["approval_sha256"]:
        raise HarnessError("Approval digest does not match the current staged payload.")
    EXPERIMENTS.mkdir(exist_ok=True)
    with (EXPERIMENTS / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run_path(config["run_id"])
        if path.exists():
            raise HarnessError("Run ID already exists. Inspect its receipt before issuing a new run ID.")
        preflight = inspect(config, plan, interactive_clear)
        emit(preflight)
        if not preflight["ready"]:
            raise HarnessError("Submission blocked by preflight.")
        retry = {"approval_basis": "explicit_plan" if approval is not None else "standing_research_policy"}
        if retry_repair is not None:
            retry = authorize(config, plan, metadata, notebook, retry_repair)
        else:
            guard_failed_workload(config, plan["target"], EXPERIMENTS, RESULTS)
        stage = path / "stage"
        write_json(stage / "kernel-metadata.json", metadata)
        write_json(stage / "harness.ipynb", notebook)
        write_json(path / "config.json", config)
        record = {
            **plan, "run_id": config["run_id"], "kind": config["kind"],
            "profile": config["profile"], "submitted_at": now(), "push_state": "pending",
            "quota_before": preflight["quota"], "timeout_seconds": config["timeout_seconds"],
            "expected_seconds": preflight["expected_seconds"], **retry,
        }
        write_json(path / "receipt.json", record)
        command = ["kernels", "push", "-p", str(stage), "--timeout", str(config["timeout_seconds"])]
        if plan["gpu"]:
            command.extend(("--accelerator", plan["accelerator"]))
        output = kaggle(*command)
        version = PUSH_VERSION.search(output)
        if not version:
            raise HarnessError("Push outcome could not be confirmed. Check Kaggle Versions before retrying.")
        record.update(push_state="confirmed", versioned_kernel=f"{plan['target']}/{version.group(1)}")
        write_json(path / "receipt.json", record)
        emit(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    execution_args(parser)
    args = parser.parse_args()
    config = read_json(args.config)
    if config["kind"] in {"dataset_sync", "dataset_mount"}:
        raise HarnessError("Use dataset-sync or dataset-mount for the corresponding CPU workload.")
    submit(config, args.approve, args.interactive_clear, execute=args.execute, retry_repair=args.retry_fixed)


if __name__ == "__main__":
    run_cli(main)
