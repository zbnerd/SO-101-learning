"""Store versioned LeRobot checkpoints in a private Hugging Face repository."""

import hashlib
import json
import shutil
from pathlib import Path

MANIFEST = "manifest.json"
OUTPUT_DIR = "act-checkpoint"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(base, path):
    size = path.stat().st_size
    blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            blob.update(chunk)
    return {"path": path.relative_to(base).as_posix(), "size": size,
            "sha256": digest(path), "git_blob": blob.hexdigest()}


def private_repo(api, repo):
    if not api.model_info(repo).private:
        raise RuntimeError("Checkpoint destination must be a private Hugging Face model repository.")


def write_manifest(checkpoint, step, identity):
    manifest = {"schema": 1, "step": step, "identity": identity,
                "files": [file_record(checkpoint, path) for path in sorted(checkpoint.rglob("*"))
                          if path.is_file() and path != checkpoint / MANIFEST]}
    path = checkpoint / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path, manifest


def save_output(checkpoint, working, step, identity):
    path, _ = write_manifest(checkpoint, step, identity)
    pending = working / (OUTPUT_DIR + ".partial")
    shutil.copytree(checkpoint, pending)
    pending.replace(working / OUTPUT_DIR)
    return {"storage": "notebook_output", "step": step, "manifest_sha256": digest(path)}


def restore_output(selection, identity, input_root=Path("/kaggle/input")):
    candidates = [path for path in input_root.rglob(OUTPUT_DIR + "/" + MANIFEST)
                  if digest(path) == selection["manifest_sha256"]]
    if len(candidates) != 1:
        raise RuntimeError("The exact Kaggle checkpoint manifest is missing or ambiguous.")
    return restore_files(candidates[0].parent, selection, identity)


def save(api, repo, checkpoint, run_id, step, identity):
    prefix = f"runs/{run_id}/{step:08}"
    path, manifest = write_manifest(checkpoint, step, identity)
    commit = api.upload_folder(repo_id=repo, repo_type="model", folder_path=checkpoint, path_in_repo=prefix,
                               commit_message=f"Checkpoint {run_id} at step {step}")
    published = api.model_info(repo, revision=commit.oid, files_metadata=True)
    if not published.private or published.sha != commit.oid:
        raise RuntimeError("Checkpoint commit is not available in the private repository.")
    files = {item.rfilename: item for item in published.siblings}
    for record in [*manifest["files"], file_record(checkpoint, path)]:
        remote = files[f"{prefix}/{record['path']}"]
        expected = record["sha256"] if remote.lfs else record["git_blob"]
        actual = remote.lfs.sha256 if remote.lfs else remote.blob_id
        if remote.size != record["size"] or actual != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch for {record['path']}.")
    return {"repo_id": repo, "revision": commit.oid, "prefix": prefix, "step": step,
            "manifest_sha256": digest(path)}


def restore(api, repo, selection, identity, cache):
    from huggingface_hub import snapshot_download

    info = api.model_info(repo, revision=selection["revision"])
    if not info.private or info.sha != selection["revision"]:
        raise RuntimeError("Checkpoint revision is unavailable in the private repository.")
    root = Path(snapshot_download(repo, repo_type="model", revision=selection["revision"],
                                  allow_patterns=[f"{selection['prefix']}/*"], cache_dir=cache,
                                  token=api.token))
    return restore_files(root / selection["prefix"], selection, identity)


def restore_files(checkpoint, selection, identity):
    manifest = json.loads((checkpoint / MANIFEST).read_text())
    if manifest["schema"] != 1 or manifest["identity"] != identity or manifest["step"] != selection["step"]:
        raise RuntimeError("Checkpoint does not match the training dataset, settings or step.")
    for record in manifest["files"]:
        name = Path(record["path"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Invalid file path in checkpoint manifest.")
        path = checkpoint / name
        if path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
            raise RuntimeError(f"Checkpoint checksum mismatch for {name}.")
    required = [
        "pretrained_model/model.safetensors", "pretrained_model/train_config.json",
        "training_state/optimizer_state.safetensors", "training_state/optimizer_param_groups.json",
        "training_state/rng_state.safetensors",
        "training_state/training_step.json",
    ]
    paths = {record["path"] for record in manifest["files"]}
    if not set(required) <= paths:
        raise RuntimeError("Checkpoint is missing model weights or training state.")
    step = json.loads((checkpoint / "training_state/training_step.json").read_text())["step"]
    if step != selection["step"]:
        raise RuntimeError("LeRobot training step does not match the checkpoint selection.")
    return checkpoint / "pretrained_model/train_config.json"
