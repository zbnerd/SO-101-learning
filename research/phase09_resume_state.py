"""Migration from Quick Save v2. Pin model, transform, training contract and data cursor."""
import hashlib
import json
from pathlib import Path

import numpy as np

ORIGIN = "dc1023a29c7ad4db142ab9fa6d2d312e22115ef544b75f508258cf11db7b93a5"
ANCILLARY = {
    "coverage.csv": "10c14837b92ec80b1243c5d2995e435b40afcb0eadb98dc54bf6041795b59336",
    "alignment.json": "f12619da29c3b5d8c78e2d67d5b55ab64a0c04aa5dd81732b53af42f2ec94f82",
    "progress.json": "9cb3533baa4f377ff00eb1ad30276549b02cf28ead8e7eaecadc67e44a2dbb5d",
}
V2 = {
    "phase09_real_media.py": "61403edde83495fdf36fe14c9a42e47d4b0056dff6b4a0c05470284e95a1b5fe",
    "phase09_real_train.py": "1f43924d168daee11d48d61dfc48a67c26b424bbb6546161acac90e38efaa7bf",
    "phase09_real_models.py": "c43d0a4ad88e5bc73a27619b26dabcd6a77f12bf7b10636fe8179d3d280207f2",
    "phase09_real_stream.py": "02d9f9e383be8f36baafadc549ceac59e832dd6d75ba88d7620668466d66c84b",
}
NAME = "real4367_diffusion_resume.pt"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def indices(n, cursor):
    # Preserve the exact within-block permutation and odd tails of the original run.
    order = np.random.default_rng([43, 0, cursor]).permutation(n)
    return np.array_split(order, (n+255)//256)


def position(rows, cursor):
    frames = steps = rank0 = episodes = 0
    for i, j in rows["spans"][:cursor]:
        n = int(rows["starts"][j]-rows["starts"][i])
        blocks = (n+255)//256
        size, extra = divmod(n, blocks)
        rank0 += extra*((size+2)//2)+(blocks-extra)*((size+1)//2)
        steps += blocks
        frames += n
        episodes = j
    return steps, frames, episodes, [rank0, frames-rank0]


def restore(inputs, latest, spec, rows):
    import torch

    directory = Path(__file__).resolve().parent
    if spec["source"] != V2 or any(sha(directory/name) != digest for name, digest in V2.items()):
        raise ValueError("v2 source contract changed")
    runtime = {p.name: sha(p) for p in directory.glob("phase09_resume_*.py")}
    paths = sorted(inputs.rglob(NAME))
    if latest.exists():
        paths.append(latest)
    if not paths:
        raise FileNotFoundError("Step 2913 체크포인트가 없습니다. 처음부터 학습하지 않습니다.")
    if position(rows, 85)[:3] != (2913, 733728, 1004) or position(
            rows, len(rows["spans"]))[:3] != (9793, 2465943, 4367):
        raise ValueError("Block schedule changed")
    best, saved_hash, origin = None, None, False
    for path in paths:
        digest = sha(path)
        original = digest == ORIGIN
        if original:
            for name, expected in ANCILLARY.items():
                if sha(path.with_name(name)) != expected:
                    raise ValueError(f"Quick Save v2 mismatch {name}")
            origin = True
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["spec"] != spec or (not original and
                (ck.get("origin") != ORIGIN or ck.get("runtime") != runtime)):
            raise ValueError(f"Unrecognized checkpoint or incompatible training settings {path}")
        epoch, cursor, step = ck["epoch"], ck["cursor"], ck["step"]
        if not ((epoch == 0 and 85 <= cursor < len(rows["spans"])) or (epoch == 1 and cursor == 0)):
            raise ValueError("Invalid epoch or cursor")
        pos = position(rows, len(rows["spans"]) if epoch else cursor)
        if step != pos[0] or len(ck["curve"]) != epoch or len(ck["rng"]) != 2:
            raise ValueError("Cursor/optimizer schedule mismatch")
        if original and (pos[:3] != (2913, 733728, 1004) or ck["sum_loss"] != 114205.92488507787
                         or ck["scaler"]["scale"] != 2048 or ck["decoded_issues"]):
            raise ValueError("Missing v2 training state")
        if not original and ck["rank_samples"] != pos[3]:
            raise ValueError("Invalid per-rank coverage")
        if not np.isfinite(ck["sum_loss"]) or not all(
                torch.isfinite(v).all() for d in (ck["stats"], ck["model"]) for v in d.values()):
            raise FloatingPointError(f"Nonfinite tensors {path}")
        if best is not None and step == best["step"] and saved_hash != digest:
            raise ValueError("Conflicting checkpoints at same step")
        if best is None or step > best["step"]:
            best, saved_hash, source = ck, digest, path
    if not origin:
        raise ValueError("원본 Quick Save v2 체크포인트 해시를 확인할 수 없습니다.")
    return best, source, runtime
