"""Publish a pinned LeRobot snapshot on CPU and verify it on a GPU read-only mount."""

from hashlib import file_digest, sha1
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys

MANIFEST = "dataset-manifest.json"
DATA_DIR = "lerobot-data"
ROOT_FILES = {"README.md", "LICENSE", "LICENSE.txt", "NOTICE", "NOTICE.txt", ".gitattributes"}


def sha_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name or not path.parts:
        raise ValueError(f"Invalid dataset path: {name}")
    return path


def verify_manifest(manifest, expected):
    if manifest["schema"] != 1 or any(manifest[k] != expected[k] for k in ("repo_id", "revision", "license")):
        raise ValueError("Dataset manifest does not match the registry.")
    sizes = {}
    for record in manifest["files"]:
        name, size, digest = record["path"], record["size"], record["sha256"]
        safe_relative(name)
        if (name in sizes or type(size) is not int or size < 0 or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("Invalid dataset manifest file entry.")
        sizes[name] = size
    if "meta/info.json" not in sizes or not any(name.startswith("data/") for name in sizes):
        raise ValueError("Dataset manifest lacks LeRobot v3 files.")
    if sum(sizes.values()) != manifest["total_bytes"] or manifest["total_bytes"] > expected["max_bytes"]:
        raise ValueError("Dataset manifest exceeds the approved storage budget.")


def publish(config, working, *, hf_api, fetch):
    ds = config["dataset"]
    info = hf_api.dataset_info(ds["repo_id"], revision=ds["revision"], files_metadata=True, token=False)
    if info.sha != ds["revision"] or not info.card_data or info.card_data.get("license") != ds["license"]:
        raise ValueError("Upstream revision or license differs from the reviewed registry entry.")
    if info.private or info.gated:
        raise ValueError("This publisher requires an accessible public upstream dataset.")
    selected = []
    for item in info.siblings:
        name = item.rfilename
        safe_relative(name)
        if name.split("/")[0] in {"data", "meta", "videos"} or name in ROOT_FILES:
            if item.size is None or item.size < 0 or not (item.lfs or item.blob_id):
                raise ValueError("Missing upstream file size or hash.")
            selected.append(item)
    budget = json.loads(Path("budget.json").read_text())
    license_text = Path(__file__).with_name("Apache-2.0.txt")
    size = sum(item.size for item in selected) + license_text.stat().st_size
    limit = min(ds["max_bytes"], budget["max_notebook_output_bytes"])
    if size > limit or size + budget["minimum_scratch_bytes"] > shutil.disk_usage(working).free:
        raise RuntimeError("Dataset download exceeds the output storage limit or free space.")
    source_root = working / DATA_DIR
    records = []
    for item in sorted(selected, key=lambda item: item.rfilename):
        name = item.rfilename
        path = Path(fetch(repo_id=ds["repo_id"], repo_type="dataset", filename=name,
                          revision=ds["revision"], local_dir=source_root, token=False))
        if path.stat().st_size != item.size:
            raise RuntimeError(f"Dataset integrity error: size mismatch for {name}")
        digest = sha_file(path)
        if item.lfs:
            if digest != item.lfs.sha256:
                raise RuntimeError(f"Dataset checksum mismatch for {name}")
        else:
            git_blob = sha1(f"blob {item.size}\0".encode(), usedforsecurity=False)
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    git_blob.update(block)
            if git_blob.hexdigest() != item.blob_id:
                raise RuntimeError(f"Dataset checksum mismatch for {name}")
        records.append({"path": name, "size": item.size, "sha256": digest})
    notice = source_root / "Apache-2.0.txt"
    shutil.copyfile(license_text, notice)
    records.append({"path": notice.name, "size": notice.stat().st_size, "sha256": sha_file(notice)})
    cache = source_root / ".cache"
    if cache.exists():
        shutil.rmtree(cache)
    meta = json.loads((source_root / "meta/info.json").read_text())
    if meta.get("codebase_version") != "v3.0":
        raise ValueError("Dataset is not in the expected LeRobot v3.0 format.")
    manifest = {
        "schema": 1, "repo_id": ds["repo_id"], "revision": ds["revision"], "license": ds["license"],
        "total_bytes": size, "files": records, "lerobot": {
            key: meta.get(key) for key in ("codebase_version", "robot_type", "fps", "total_frames",
                                           "total_episodes", "total_tasks")
        },
    }
    verify_manifest(manifest, ds)
    (working / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Verified {len(records)} files ({size} bytes) for {ds['repo_id']}@{ds['revision']}.", flush=True)


def mounted_dataset(dataset, input_root=Path("/kaggle/input")):
    # Kaggle mount names can be short or namespaced. The exact manifest hash is the identity.
    paths = [p for p in input_root.rglob(MANIFEST)
             if p.stat().st_size <= 4 * 1024 * 1024 and sha_file(p) == dataset["manifest_sha256"]]
    if len(paths) != 1:
        raise RuntimeError("Dataset manifest is missing or ambiguous in /kaggle/input.")
    manifest_path = paths[0]
    manifest = json.loads(manifest_path.read_text())
    verify_manifest(manifest, dataset)
    root = manifest_path.parent / DATA_DIR
    resolved = root.resolve()
    if not resolved.is_relative_to(input_root.resolve()):
        raise ValueError("Dataset mount escapes /kaggle/input.")
    for record in manifest["files"]:
        path = root / safe_relative(record["path"])
        if (not path.resolve().is_relative_to(resolved) or not path.is_file()
                or path.stat().st_size != record["size"] or sha_file(path) != record["sha256"]):
            raise RuntimeError(f"Dataset integrity error: {record['path']}")
    return root, manifest


def main():
    if not Path("/kaggle/input").is_dir() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Dataset publication is restricted to a Kaggle CPU batch.")
    from huggingface_hub import HfApi, hf_hub_download

    config = json.loads(Path(sys.argv[1]).read_text())
    publish(config, Path(sys.argv[2]), hf_api=HfApi(), fetch=hf_hub_download)


if __name__ == "__main__":
    main()
