"""Offline GPU job input. The producer is a single persistent CPU subprocess."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
import traceback

import numpy as np

from phase09_real_stream import SIZE
from phase09_resume_state import NAME, ORIGIN, position, sha
from phase09_vault import write
from phase09_vault_codec import Reader, combined, load_timeline, raw_hash
from phase09_vault_state import verify_saved
from phase09_vault_metrics import cpu, delta

ROOT = Path(os.environ.get("SO101_CACHE_ROOT", "/kaggle/input/datasets/geekdele/so101-bench-real-rgb-4367"))


def contract(root):
    """Pin the complete index and timeline before a single update can run."""
    spec = json.loads(Path(__file__).with_name("vault-contract.json").read_text())
    entries, paths = combined(root)
    for key, digest in spec["index"].items():
        if sha(paths[key]) != digest:
            raise ValueError(f"Cache manifest or timeline changed {key}")
    if hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest() != spec["entries"]:
        raise ValueError("Wrong cache version")
    return spec, paths


def read_rows():
    _, paths = contract(ROOT)
    return load_timeline(paths["timeline.npz"])


def restore(inputs, latest, spec, rows):
    import torch

    here = Path(__file__).resolve().parent
    fixed = json.loads((here/"vault-contract.json").read_text())
    best, path = verify_saved(inputs, rows, spec, fixed["checkpoint"])
    runtime = {p.name: sha(p) for p in here.glob("phase09_*.py")}
    runtime["vault-contract.json"] = sha(here/"vault-contract.json")
    state_hash = sha(path)
    for file in sorted(inputs.rglob(NAME))+([latest] if latest.exists() else []):
        if file.parent.name in ("real_diffusion", "real_diffusion_continue"):
            continue
        ck = torch.load(file, map_location="cpu", weights_only=True)
        if (ck["spec"] != spec or ck.get("origin") != ORIGIN or ck.get("runtime") != runtime
                or not ((ck["epoch"] == 0 and 97 < ck["cursor"] < 289) or
                        (ck["epoch"] == 1 and ck["cursor"] == 0))
                or len(ck["curve"]) != ck["epoch"] or len(ck["rng"]) != 2
                or not np.isfinite(ck["sum_loss"])):
            raise ValueError(f"Incompatible continuation {file}")
        step, frames, ep, counts = position(rows, ck["cursor"] or 289)
        if step != ck["step"] or ck["rank_samples"] != counts or any(
                not torch.isfinite(v).all() for v in ck["model"].values()):
            raise ValueError("Invalid saved model or rank counts")
        if any(not torch.equal(value, ck["stats"][k]) for k,value in best["stats"].items()):
            raise ValueError("Normalization changed")
        digest = sha(file)
        if step == best["step"] and digest != state_hash:
            raise ValueError("Conflicting saved states")
        if step > best["step"]:
            best, path, state_hash = ck, file, digest
    return best, path, runtime


def produce(tmp):
    meta = json.loads((tmp/"feed.json").read_text())
    first = meta["cursor"]
    blocks = {}
    for index in ROOT.rglob("rgb-part-*.json"):
        part = json.loads(index.read_text())
        for b in part["blocks"]:
            name = "rgb-%03d.bin" % b["index"]
            blocks[b["index"]] = (b, index.parent/name, part["files"][name][1])
    for number in range(first, len(meta["spans"])):
        while number >= first+2 and not (tmp/f"{number-2}.done").exists():
            if os.getppid() != meta["parent"]:
                return
            sleep(.04)
        tick, base = monotonic(), cpu()
        info, src, digest = blocks[number]
        write(tmp/"cache.json", dict(block=number, task="마운트에서 압축 블록 읽기"))
        packed = src.read_bytes()
        if hashlib.sha256(packed).hexdigest() != digest:
            raise ValueError(f"Encoded data mismatch {src.name}")
        read = monotonic()-tick
        write(tmp/"cache.json", dict(block=number, task="무손실 복원과 픽셀 검증"))
        path = tmp/f"batch{number%2}.npy"
        target = np.lib.format.open_memmap(path, mode="w+", dtype="uint8",
                                            shape=(info["frames"],2,*SIZE))
        Reader(src).unpack(target, packed)
        del packed
        if raw_hash(target) != info["rgb_sha256"]:
            raise ValueError(f"RGB bytes changed in {src.name}")
        target.flush()
        del target
        write(tmp/f"{number}.supply", dict(**delta(base), read_hash_s=read,
              uncompress_verify_s=monotonic()-tick-read, bytes=src.stat().st_size))
        write(tmp/"cache.json", dict(block=number, task="입력 준비 완료"))
        write(tmp/f"{number}.ready", info["issues"])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        produce(folder)
    except BaseException:
        write(folder/"error.json", traceback.format_exc())
        raise
