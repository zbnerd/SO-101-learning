import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from common import DEFAULTS, EXPERIMENTS, HarnessError, check_cli, emit, kaggle, read_json, receipt, run_cli, run_path, worker, write_json


def cell_source(notebook):
    cells = notebook["cells"]
    if len(cells) != 1 or cells[0]["cell_type"] != "code":
        return None
    return "".join(cells[0]["source"])


def adopt(run_id, version):
    path = run_path(run_id)
    with (EXPERIMENTS / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = receipt(run_id)
        if record.get("versioned_kernel"):
            raise HarnessError("The push already has a confirmed version.")
        target = f"{record['target']}/{version}"
        with TemporaryDirectory(prefix="so101-reconcile-") as directory:
            kaggle("kernels", "pull", target, "-p", directory)
            matching = list(Path(directory).glob("*.ipynb"))
            staged = read_json(path / "stage/harness.ipynb")
            if len(matching) != 1 or cell_source(read_json(matching[0])) != cell_source(staged):
                raise HarnessError("Selected Kaggle version does not match the original staged notebook.")
        record.update(push_state="confirmed", versioned_kernel=target)
        write_json(path / "receipt.json", record)
        return record


def main():
    parser = argparse.ArgumentParser(description="Inspect a batch or reconcile a pending submission.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", help="Kaggle owner/notebook[/version]")
    group.add_argument("--run", help="Local run ID")
    parser.add_argument("--adopt-version", type=int, help="Attach a verified Kaggle version to a pending local receipt.")
    args = parser.parse_args()
    if args.adopt_version is not None and (not args.run or args.adopt_version <= 0):
        parser.error("--adopt-version needs --run and a positive version.")
    check_cli()
    if args.adopt_version is not None:
        emit(adopt(args.run, args.adopt_version))
        return
    target = receipt(args.run)["versioned_kernel"] if args.run else args.target or DEFAULTS["gpu_kernel"]
    state, _ = worker(target)
    emit({"kernel": target, "status": state.value, "active": state.active,
          "interactive_status": "verify in Kaggle Active Events"})


if __name__ == "__main__":
    run_cli(main)
