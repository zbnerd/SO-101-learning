"""Package the selected workload in the single code_file that Kaggle uploads."""

import base64
from hashlib import sha256
from io import BytesIO
import json
import zipfile

from common import BUDGET, DEFAULTS, ROOT, HarnessError, read_json
from config import validate
from dataset_registry import entry, verification_path

FILES = {
    "phase0": ["simulation/smoke.py", "training/gpu_smoke.py", "training/smoke_policy.py",
               "configs/phase0-requirements.txt", "configs/act-smoke-requirements.txt"],
    "dataset_sync": ["datasets/persistent.py", "datasets/Apache-2.0.txt", "configs/dataset-requirements.txt"],
    "dataset_mount": ["datasets/persistent.py", "datasets/mount_smoke.py"],
    "act_train": ["training/act.py", "training/checkpoint.py", "training/smoke_policy.py", "datasets/persistent.py",
                  "configs/act-requirements.txt", "configs/act-smoke-requirements.txt"],
}


def package(config, cpu_storage=None):
    validate(config)
    kind = config["kind"]
    enriched = dict(config)
    original = read_json(ROOT / "kernel-metadata.json")
    if original["id"] != DEFAULTS["gpu_kernel"]:
        raise HarnessError("GPU notebook does not match kernel-metadata.json.")
    metadata = {**original, "code_file": "harness.ipynb", "is_private": True}
    if kind in {"dataset_sync", "dataset_mount"}:
        metadata = {
            "id": cpu_storage["source"], "title": cpu_storage["title"], "code_file": "harness.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": kind == "dataset_sync",
        }
    else:
        metadata.update(enable_gpu=True, enable_tpu=False, enable_internet=True,
                        machine_shape=DEFAULTS["accelerator"], docker_image_pinning_type="original")
    if kind in {"dataset_mount", "act_train"}:
        name = config["dataset"]["name"]
        dataset = entry(name)
        path = verification_path(name)
        if not path.is_file():
            raise HarnessError(f"Run dataset-verify for {name} before planning an input-consuming job.")
        verified = read_json(path)
        if (verified["manifest_sha256"] != config["dataset"]["manifest_sha256"]
                or any(verified[field] != dataset[field] for field in ("repo_id", "revision", "storage"))):
            raise HarnessError("Verified dataset identity changed. Re-verify and update the ACT config.")
        sources = "kernel_sources" if dataset["storage"]["kind"] == "notebook_output" else "dataset_sources"
        metadata[sources] = [dataset["storage"]["source"]]
        enriched["dataset"] = {**dataset, **config["dataset"], "storage_version": verified["version"]}
        if kind == "act_train":
            enriched["training"] = {**config["training"],
                                    "shutdown_margin": DEFAULTS["smoke_checkpoint_shutdown_margin_seconds"]
                                    if config["profile"] == "smoke" else DEFAULTS["checkpoint_shutdown_margin_seconds"]}

    checkpoint_source = None
    if kind == "act_train" and config["profile"] == "smoke" and "resume" in config:
        checkpoint_source = config["resume"]
        target = DEFAULTS["checkpoint_resume_kernel"]
        metadata.pop("id_no", None)
        metadata.update(id=target, title=target.split("/")[1])
        metadata.setdefault("kernel_sources", []).append(checkpoint_source["kernel"].rsplit("/", 1)[0])

    payload = BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        members = {"config.json": canonical(enriched), "budget.json": canonical(BUDGET)}
        members.update({name: (ROOT / name).read_bytes() for name in FILES[kind]})
        for name, content in members.items():
            archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
    raw = payload.getvalue()
    bundle_sha = sha256(raw).hexdigest()
    source = (ROOT / "scripts/remote_bootstrap.py").read_text()
    source += f"\nPAYLOAD = {base64.b64encode(raw).decode()!r}\n\n\nbootstrap(PAYLOAD, {bundle_sha!r})\n"
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"id": "run", "cell_type": "code", "metadata": {}, "source": source,
                   "execution_count": None, "outputs": []}],
    }
    digest = sha256(canonical({"metadata": metadata, "source": source})).hexdigest()
    plan = {
        "target": metadata["id"], "gpu": metadata["enable_gpu"],
        "accelerator": metadata.get("machine_shape"), "bundle_sha256": bundle_sha,
        "approval_sha256": digest, "dataset_source": enriched.get("dataset", {}).get("storage"),
        "dataset_version": enriched.get("dataset", {}).get("storage_version"),
        "dataset_manifest_sha256": config.get("dataset", {}).get("manifest_sha256"),
        "checkpoint_source": checkpoint_source,
    }
    return plan, metadata, notebook


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
