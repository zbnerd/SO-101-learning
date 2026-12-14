"""Embedded entry point for Kaggle's single notebook upload."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import venv
import zipfile


def bootstrap(encoded, expected_sha):
    start = time.monotonic()
    working = Path("/kaggle/working")
    temp = Path("/kaggle/temp")
    if not working.is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("This entry point must run in a Kaggle batch session.")
    temp.mkdir(exist_ok=True)
    payload = base64.b64decode(encoded)
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise RuntimeError("Bundle SHA-256 mismatch.")
    root = Path(tempfile.mkdtemp(prefix="so101-", dir=temp))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(root)
    config = json.loads((root / "config.json").read_text())
    budget = json.loads((root / "budget.json").read_text())
    kind = config["kind"]
    deadline = start + config["timeout_seconds"]
    (working / "provenance.json").write_text(json.dumps({
        "bundle_sha256": expected_sha, "run_id": config["run_id"], "kind": kind,
        "python": sys.version.split()[0],
    }) + "\n")
    env = dict(os.environ, HF_HOME=str(temp / "hf"), PYTHONUNBUFFERED="1",
               PIP_CACHE_DIR=str(temp / "pip"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               SO101_DEADLINE=str(deadline))
    if kind in {"dataset_sync", "dataset_mount"}:
        env["CUDA_VISIBLE_DEVICES"] = ""
    act_smoke = kind == "act_train" and config["profile"] == "smoke"
    if kind == "act_train":
        env["CUDA_VISIBLE_DEVICES"] = "0"
        if not act_smoke and sys.version_info[:2] != (3, 13):
            raise RuntimeError("The ACT lock targets Kaggle Linux x86_64 Python 3.13.")

    def run(command):
        remaining = deadline - time.monotonic() - 10
        if remaining <= 0:
            raise TimeoutError("Kaggle session is near its time limit.")
        subprocess.run(command, env=env, cwd=root, check=True, timeout=remaining)

    def python_env(name, lock, system_packages=False):
        target = root / name
        venv.EnvBuilder(with_pip=False, system_site_packages=system_packages).create(target)
        interpreter = str(target / "bin/python")
        pip = [sys.executable, "-m", "pip", "--python", interpreter, "--disable-pip-version-check"]
        extra = ["--only-binary=:all:", "--no-deps"] if system_packages else []
        run([*pip, "install", "-q", *extra, "-r", str(root / "configs" / lock)])
        if not system_packages:
            run([*pip, "check"])
        return interpreter

    def smoke_python_env():
        return python_env("act-venv", "act-smoke-requirements.txt", system_packages=True)

    outcome = "error"
    try:
        if shutil.disk_usage(temp).free < budget["minimum_scratch_bytes"]:
            raise RuntimeError("Insufficient Kaggle scratch capacity.")
        if kind == "act_train" and not act_smoke and shutil.disk_usage(temp).free < 12 * 1024**3:
            raise RuntimeError("Insufficient scratch capacity for the CUDA environment and checkpoints.")
        python = sys.executable
        if act_smoke:
            python = smoke_python_env()
        elif kind != "dataset_mount":
            lock = {"act_train": "act-requirements.txt", "phase0": "phase0-requirements.txt",
                    "dataset_sync": "dataset-requirements.txt"}[kind]
            python = python_env("venv", lock)
        if kind == "act_train" and not act_smoke:
            try:
                from kaggle_secrets import UserSecretsClient
                env["HF_CHECKPOINT_TOKEN"] = UserSecretsClient().get_secret("HF_CHECKPOINT_TOKEN")
            except Exception:
                raise RuntimeError("Kaggle Secret HF_CHECKPOINT_TOKEN is unavailable.") from None
        entry = {"phase0": "simulation/smoke.py", "dataset_sync": "datasets/persistent.py",
                 "dataset_mount": "datasets/mount_smoke.py", "act_train": "training/act.py"}[kind]
        out = working
        if kind == "phase0":
            out = root / "smoke"
        run([python, str(root / entry), str(root / "config.json"), str(out)])
        if kind == "phase0":
            metrics = json.loads((out / "metrics.json").read_text())
            if len(metrics["gpu_inventory"]) != 2 or any("T4" not in name for name in metrics["gpu_inventory"]):
                raise RuntimeError("The Phase 0 GPU smoke requires two visible Tesla T4 devices.")
            run([smoke_python_env(), str(root / "training/gpu_smoke.py"), str(root / "config.json"), str(out)])
            shutil.copyfile(out / "metrics.json", working / "metrics.json")
        total = sum(p.stat().st_size for p in working.rglob("*") if p.is_file())
        if total > budget["max_notebook_output_bytes"]:
            raise RuntimeError("Notebook output exceeds the configured storage limit.")
        outcome = "complete"
    finally:
        (working / "runtime.json").write_text(json.dumps({
            "runtime_seconds": round(time.monotonic() - start, 3), "runtime_outcome": outcome,
        }) + "\n")
