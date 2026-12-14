"""Read the checked-in dataset catalog and report small verification receipts."""

import argparse
import json

from common import ROOT, RUN_ID, SHA, SLUG, HarnessError, NotebookAccessError, check_cli, emit, kaggle, read_json, run_cli, worker


def entries():
    return read_json(ROOT / "configs/datasets.yaml")["datasets"]


def entry(name):
    catalog = entries()
    if not RUN_ID.fullmatch(name) or name not in catalog:
        raise HarnessError(f"Unknown dataset key: {name}")
    item = catalog[name]
    source = item["storage"]
    if (not SLUG.fullmatch(item["repo_id"]) or not SHA.fullmatch(item["revision"])
            or item["license"] != "apache-2.0"
            or type(item["max_bytes"]) is not int or item["max_bytes"] <= 0
            or source["kind"] not in {"notebook_output", "private_dataset"}
            or not SLUG.fullmatch(source["source"])):
        raise HarnessError("Invalid dataset registry entry or unsupported license.")
    return item


def verification_path(name):
    entry(name)
    return ROOT / "results/datasets" / name / "verified.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--remote", action="store_true")
    args = parser.parse_args()
    if args.name is None:
        emit(entries())
        return
    path = verification_path(args.name)
    result = {"name": args.name, **entry(args.name),
              "verified": read_json(path) if path.exists() else None}
    if args.remote:
        check_cli()
        storage = result["storage"]
        target = storage["source"]
        try:
            if storage["kind"] == "notebook_output":
                result["remote"] = {"status": worker(target)[0].value}
            else:
                result["remote"] = json.loads(kaggle("datasets", "status", target, "--format", "json"))
        except NotebookAccessError as exc:
            from preflight import owned_notebook_state

            try:
                result["remote"] = {"status": owned_notebook_state(target), "status_error": str(exc)}
            except HarnessError as discovery_error:
                emit({**result, "remote": {"status": "unknown", "error": str(discovery_error)}})
                return 2
        except HarnessError as exc:
            emit({**result, "remote": {"status": "unknown", "error": str(exc)}})
            return 2
    emit(result)


if __name__ == "__main__":
    run_cli(main)
