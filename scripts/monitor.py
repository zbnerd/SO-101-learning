"""Poll an exact notebook version, persist state transitions and collect at termination."""

import argparse
from time import monotonic, sleep

from collect import collect
from common import BUDGET, HarnessError, check_cli, emit, now, read_json, receipt, run_cli, run_path, worker, write_json


def monitor(run_id, wait_seconds, interval):
    record = receipt(run_id)
    target = record["versioned_kernel"]
    path = run_path(run_id) / "status-history.json"
    history = read_json(path) if path.exists() else []
    deadline = monotonic() + wait_seconds
    errors = 0
    while True:
        try:
            status, failure = worker(target)
        except HarnessError:
            errors += 1
            if errors >= 3 or monotonic() >= deadline:
                raise
        else:
            errors = 0
            if not history or history[-1]["status"] != status.value:
                history.append({"observed_at": now(), "status": status.value})
                write_json(path, history)
            emit({"target": target, **history[-1]})
            if status.terminal:
                result = collect(run_id, status, failure)
                return 0 if result["success"] or result["paused"] else 2
            if not status.active:
                raise HarnessError(f"{target} has no running or completed batch ({status.value}).")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise HarnessError("Monitoring window ended. Check the existing Kaggle version before any new submission.")
        sleep(min(interval, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--wait-seconds", type=int, default=BUDGET["monitor_timeout_seconds"])
    parser.add_argument("--poll-seconds", type=int, default=BUDGET["poll_seconds"])
    args = parser.parse_args()
    if args.wait_seconds < 1 or not 5 <= args.poll_seconds <= 60:
        parser.error("Use a positive wait and 5–60 second polling interval.")
    check_cli()
    return monitor(args.run_id, args.wait_seconds, args.poll_seconds)


if __name__ == "__main__":
    run_cli(main)
