"""Compute a budget and precheck a specific validated experiment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from bundle import package
from collect import download_small
from common import (BUDGET, DEFAULTS, EXPERIMENTS, RESULTS, HarnessError, NotebookAccessError,
                    check_cli, emit, kaggle, quota, read_json, run_cli, sha_file, worker)


def owned_notebook_state(target):
    """Use the unfiltered authenticated catalogue as independent existence evidence."""
    owner = target.split("/")[0]
    anchor = DEFAULTS["gpu_kernel"]
    if owner != anchor.split("/")[0]:
        raise HarnessError("Initial creation is restricted to the configured Kaggle owner.")
    command = ["kernels", "list", "--mine", "--format", "json", "--page-size", "200"]
    refs, seen = set(), set()
    token = None
    for _ in range(100):
        output = kaggle(*(command if token is None else [*command, "--page-token", token])).strip()
        header = re.match(r"^Next Page Token = (\S+)\n", output)
        body = output[header.end():] if header else output
        try:
            rows = [] if body == "Not found" else json.loads(body)
            if not isinstance(rows, list):
                raise ValueError
            refs.update(row["ref"] for row in rows)
        except (ValueError, TypeError, KeyError) as exc:
            raise HarnessError("Kaggle did not return a verifiable owned-notebook catalogue.") from exc
        if target in refs:
            return "EXISTS_STATUS_UNAVAILABLE"
        if not header:
            if anchor not in refs:
                raise HarnessError("Cannot verify owner using the configured GPU notebook in the owned catalogue.")
            return "NOT_LISTED_FOR_OWNER"
        token = header.group(1)
        if token in seen:
            break
        seen.add(token)
    raise HarnessError("Kaggle owned-notebook pagination was incomplete.")


def estimates(config, plan):
    samples = []
    for path in RESULTS.glob("*/report.json"):
        row = read_json(path)
        if (row.get("kind"), row.get("profile"), row.get("accelerator")) != (
                config["kind"], config["profile"], plan["accelerator"]):
            continue
        if row.get("success") and not row.get("paused") and row.get("runtime_seconds"):
            samples.append(row["runtime_seconds"])
    hard_seconds = config["timeout_seconds"]
    return min(round(median(samples)), hard_seconds) if samples else hard_seconds



def phase0_blockers(config):
    reports = [read_json(path) for path in RESULTS.glob("*/report.json")]
    passed = [report for report in reports if report["success"] and report["state"] == "COMPLETE"]
    manifest = config["dataset"]["manifest_sha256"]
    matching = [report for report in passed if (report.get("metrics") or {}).get("dataset_sha256") == manifest]
    mount_pass = any(report["kind"] == "dataset_mount" and report["metrics"].get("read_only_input")
                     and report["metrics"].get("internet_enabled") is False for report in matching)
    gpu_pass = any(report["kind"] == "phase0"
                   and (report.get("metrics") or {}).get("gpu_smoke", {}).get("act_forward_backward") == "pass"
                   for report in passed)
    blockers = []
    if not mount_pass:
        blockers.append("Phase 0-B needs a successful offline mount report for this dataset.")
    if not gpu_pass:
        blockers.append("Phase 0-C needs a successful two-T4 GPU smoke report.")
    if config["profile"] == "smoke" and "resume" not in config:
        return blockers

    act_reports = [report for report in matching if report["kind"] == "act_train" and report["profile"] == "smoke"]
    checkpoints = {(report["kernel"], report["checkpoint"]["manifest_sha256"]) for report in act_reports
                   if report["metrics"]["step"] == 100 and report["metrics"]["resumed_from_step"] == 0
                   and report.get("checkpoint") and report["checkpoint"]["step"] == 100
                   and report["checkpoint"].get("storage") == "notebook_output"}
    if config["profile"] == "smoke":
        selected = config["resume"]
        if (selected["kernel"], selected["manifest_sha256"]) not in checkpoints:
            blockers.append("The selected Phase 0-D checkpoint must come from a collected 100-step smoke.")
    elif not any(report["metrics"].get("step") == 101
                 and (report["metrics"].get("resumed_checkpoint_kernel"),
                      report["metrics"].get("resumed_checkpoint_manifest")) in checkpoints
                 and (report["metrics"].get("restored_optimizer") or {}).get("max_adamw_step") == 100
                 for report in act_reports):
        blockers.append("Phase 0-D must complete a separate checkpoint restore and step 101 before training.")
    return blockers


def inspect(config, plan, interactive_clear):
    blockers = []
    states = {}
    try:
        check_cli()
    except HarnessError as exc:
        return {**plan, "run_id": config["run_id"], "ready": False, "blockers": [*blockers, str(exc)]}

    snapshot = None
    if plan["gpu"]:
        try:
            snapshot = quota()
        except HarnessError as exc:
            blockers.append(str(exc))

    creating = plan.get("create_notebook", False)
    targets = [plan["target"]]
    if plan["target"] != DEFAULTS["gpu_kernel"]:
        targets.append(DEFAULTS["gpu_kernel"])
    for path in EXPERIMENTS.glob("*/receipt.json"):
        record = read_json(path)
        if creating and record["target"] == plan["target"]:
            blockers.append(f"Existing local submission receipt for {record['run_id']}.")
        if not record.get("versioned_kernel"):
            blockers.append(f"Unconfirmed earlier push: {record['run_id']}. Check Kaggle Versions.")
        elif not (RESULTS / record["run_id"] / "report.json").is_file():
            targets.append(record["versioned_kernel"])

    for target in dict.fromkeys(targets):
        try:
            state, _ = worker(target)
            states[target] = state.value
            if creating and target == plan["target"]:
                blockers.append(f"{target} already exists. Use the existing-notebook workflow.")
            if state.active:
                blockers.append(f"{target} is {state.value}.")
        except NotebookAccessError as exc:
            if creating and target == plan["target"]:
                try:
                    states[target] = owned_notebook_state(target)
                    if states[target] != "NOT_LISTED_FOR_OWNER":
                        blockers.append(f"{target} exists but its status cannot be verified.")
                except HarnessError as lookup:
                    blockers.append(str(lookup))
            else:
                blockers.append(str(exc))
        except HarnessError as exc:
            blockers.append(str(exc))

    if config["kind"] == "act_train":
        blockers.extend(phase0_blockers(config))
    source = plan["dataset_source"]
    if source:
        try:
            if source["kind"] == "notebook_output":
                state, _ = worker(source["source"])
                states[source["source"]] = state.value
                if state.value != "COMPLETE":
                    raise HarnessError("CPU dataset publisher needs a completed output before training.")
                with TemporaryDirectory(prefix="so101-preflight-") as directory:
                    path = Path(directory)
                    filename = "dataset-manifest.json"
                    if (filename not in download_small(source["source"], {filename}, path)
                            or sha_file(path / filename) != plan["dataset_manifest_sha256"]):
                        raise HarnessError("Current CPU dataset output differs from the verified manifest.")
            else:
                status = json.loads(kaggle("datasets", "status", source["source"], "--format", "json"))
                if (status.get("current_version_number") != plan["dataset_version"]
                        or str(status.get("status", "")).lower() != "ready"):
                    raise HarnessError("Private Kaggle dataset is not at the verified READY version.")
        except (HarnessError, ValueError, KeyError) as exc:
            blockers.append(str(exc))

    checkpoint = plan.get("checkpoint_source")
    if checkpoint:
        try:
            source = checkpoint["kernel"].rsplit("/", 1)[0]
            for ref in (source, checkpoint["kernel"]):
                states[ref] = worker(ref)[0].value
                if states[ref] != "COMPLETE":
                    raise HarnessError(f"Checkpoint source {ref} must be COMPLETE.")
                with TemporaryDirectory(prefix="so101-checkpoint-") as directory:
                    path = Path(directory)
                    name = "checkpoint.json"
                    if name not in download_small(ref, {name}, path):
                        raise HarnessError(f"No checkpoint receipt for {ref}.")
                    saved = read_json(path / name)
                    if any(saved[key] != checkpoint[key] for key in ("manifest_sha256", "step")):
                        raise HarnessError("Current Kaggle checkpoint output differs from the pinned smoke receipt.")
        except (HarnessError, ValueError, KeyError) as exc:
            blockers.append(str(exc))

    expected_seconds = estimates(config, plan)
    budget = None
    if snapshot:
        gpu = snapshot["GPU"]
        multiplier = BUDGET["t4_initial_charge_multiplier"]
        reserve = gpu["total_hours"] * BUDGET["reserve_fraction"]
        # CLI numbers are rounded to 0.01 h. Leave a full quantum for preflight uncertainty.
        worst = config["timeout_seconds"] * multiplier / 3600
        expected = expected_seconds * multiplier / 3600
        budget = {
            "reserve_hours": reserve, "charge_multiplier": multiplier,
            "expected_gpu_hours": round(expected, 3),
            "worst_case_gpu_hours": round(worst, 3),
            "expected_remaining_hours": round(gpu["remaining_hours"] - expected, 3),
            "worst_case_remaining_hours": round(gpu["remaining_hours"] - worst, 3),
        }
        if gpu["remaining_hours"] - worst - 0.01 < reserve:
            blockers.append("GPU budget would enter the recovery reserve.")
        if datetime.fromisoformat(gpu["refresh_at"]) <= datetime.now(timezone.utc):
            blockers.append("Kaggle returned an expired quota window. Check again after refresh.")

    return {**plan, "run_id": config["run_id"], "ready": not blockers, "blockers": blockers,
            "batch_statuses": states, "interactive_clear_confirmed": interactive_clear,
            "interactive_visibility": "user confirmed" if interactive_clear else "batch-only workspace; CLI cannot list web sessions",
            "quota": snapshot, "gpu_budget": budget, "expected_seconds": expected_seconds,
            "timeout_seconds": config["timeout_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--interactive-clear", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    plan, _, _ = package(config)
    result = inspect(config, plan, args.interactive_clear)
    emit(result)
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    run_cli(main)
