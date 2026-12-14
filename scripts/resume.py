"""Prepare or submit ACT resumption at an exact verified checkpoint commit."""

import argparse
from pathlib import Path

from common import RESULTS, HarnessError, read_json, receipt, run_cli
from submit import execution_args, submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="New run config with a new ID and desired total step count.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-run", help="Use the checkpoint receipt in a previously collected run.")
    source.add_argument("--checkpoint", type=Path, help="Use a saved CHECKPOINT JSON record.")
    parser.add_argument("--create", action="store_true")
    execution_args(parser)
    args = parser.parse_args()
    config = read_json(args.config)
    if config["kind"] != "act_train":
        raise HarnessError("Only ACT training can resume.")
    if args.from_run:
        from common import run_path

        run_path(args.from_run)
    path = args.checkpoint or RESULTS / args.from_run / "checkpoint.json"
    checkpoint = read_json(path)
    if config["profile"] == "smoke":
        if checkpoint.get("storage") != "notebook_output":
            raise HarnessError("Phase 0 smoke restore requires its saved Kaggle Notebook Output.")
        kernel = receipt(args.from_run)["versioned_kernel"] if args.from_run else checkpoint["kernel"]
        config["resume"] = {"kernel": kernel, "manifest_sha256": checkpoint["manifest_sha256"],
                            "step": checkpoint["step"]}
    else:
        if checkpoint["repo_id"] != config["training"]["checkpoint_repo"]:
            raise HarnessError("Checkpoint repository does not match the requested run.")
        config["resume"] = {key: checkpoint[key] for key in ("revision", "prefix", "step")}
    submit(config, args.approve, args.interactive_clear, execute=args.execute, retry_repair=args.retry_fixed,
           create_notebook=args.create)


if __name__ == "__main__":
    run_cli(main)
