"""Verify a saved dataset by transferring only its small manifest."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from collect import download_small
from common import BUDGET, ROOT, HarnessError, WorkerStatus, check_cli, emit, kaggle, now, read_json, run_cli, sha_file, worker, write_json
from dataset_registry import entry, verification_path

import sys
sys.path.insert(0, str(ROOT / "datasets"))
from persistent import MANIFEST, verify_manifest


def verify(name, version=None, manifest_path=None):
    dataset = entry(name)
    storage = dataset["storage"]
    with TemporaryDirectory(prefix="so101-dataset-verify-") as directory:
        if storage["kind"] == "notebook_output":
            if version is None or version <= 0 or manifest_path is not None:
                raise HarnessError("Specify the exact completed CPU notebook --version.")
            target = f"{storage['source']}/{version}"
            if worker(target)[0] != WorkerStatus.COMPLETE:
                raise HarnessError("Dataset CPU notebook version must be COMPLETE.")
            path = Path(directory) / MANIFEST
            if MANIFEST not in download_small(target, {MANIFEST}, path.parent):
                raise HarnessError("No dataset manifest in the saved CPU notebook output.")
            # Kernel input metadata accepts an unversioned slug. Verify what it points at now, too.
            if worker(storage["source"])[0] != WorkerStatus.COMPLETE:
                raise HarnessError("The current CPU notebook must also be COMPLETE.")
            latest = Path(directory) / "latest"
            latest.mkdir()
            if (MANIFEST not in download_small(storage["source"], {MANIFEST}, latest)
                    or sha_file(latest / MANIFEST) != sha_file(path)):
                raise HarnessError("Current Notebook Output differs from the selected version.")
        else:
            # Optional promotion via the Kaggle UI. Only the operator-exported manifest is read locally.
            status = json.loads(kaggle("datasets", "status", storage["source"], "--format", "json"))
            current = status.get("current_version_number")
            if (not current or version != current or str(status.get("status", "")).lower() != "ready"
                    or manifest_path is None):
                raise HarnessError("Provide --manifest for the current READY private dataset --version.")
            path = manifest_path
        if path.stat().st_size > BUDGET["max_download_bytes"]:
            raise HarnessError("Dataset manifest exceeds the local download budget.")
        manifest = read_json(path)
        verify_manifest(manifest, dataset)
        result = {
            "repo_id": dataset["repo_id"], "revision": dataset["revision"], "license": dataset["license"],
            "storage": storage, "version": version, "manifest_sha256": sha_file(path),
            "total_bytes": manifest["total_bytes"], "file_count": len(manifest["files"]),
            "lerobot": manifest.get("lerobot"), "verified_at": now(),
        }
    write_json(verification_path(name), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    check_cli()
    emit(verify(args.name, args.version, args.manifest))


if __name__ == "__main__":
    run_cli(main)
