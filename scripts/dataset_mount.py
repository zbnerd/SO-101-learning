"""Plan a separate, offline CPU session to verify an existing Kaggle dataset input."""

import argparse

from common import DEFAULTS, HarnessError, read_json, run_cli
from dataset_registry import verification_path
from submit import execution_args, submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--create", action="store_true")
    execution_args(parser)
    args = parser.parse_args()
    path = verification_path(args.name)
    if not 1 <= args.attempt <= 99 or not path.is_file():
        raise HarnessError("Mount check needs a verified dataset and an attempt from 1 to 99.")
    verified = read_json(path)
    target = DEFAULTS["dataset_mount_kernel"]
    config = {
        "kind": "dataset_mount", "profile": "dataset_sync",
        "run_id": f"mount-{args.name}-{verified['revision'][:10]}-{args.attempt:02}",
        "timeout_seconds": 600,
        "dataset": {"name": args.name, "manifest_sha256": verified["manifest_sha256"]},
    }
    submit(config, args.approve, args.interactive_clear, create_notebook=args.create,
           cpu_storage={"source": target, "title": target.split("/")[1]},
           execute=args.execute, retry_repair=args.retry_fixed)


if __name__ == "__main__":
    run_cli(main)
