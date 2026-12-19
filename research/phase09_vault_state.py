"""Read-only source audit and strict transition from the two saved Diffusion runs."""
import hashlib
import json
from pathlib import Path

import numpy as np

from phase09_real_media import REVISION
from phase09_resume_state import ANCILLARY, NAME, ORIGIN, V2, position, sha

# Read-only audit in geekdele/01-so101-raw-cpu v1, independent of future mounts.
V4_SHA256 = "255829f6a2ae4dd5c3280cce3c7b365bd65bb269ff0d9e5fe4fa7f7733feeae9"
V4 = {
    "coverage.csv": "b790bd6fda9c44956ad50ef28014d6891a2b00ac708e0000cd1be5c2f88445c3",
    "alignment.json": ANCILLARY["alignment.json"],
    "progress.json": "c55a0cdfe9c554decbbc3689f5466ceafece91190944829bd7c02020c4a8566f",
    "blocks.jsonl": "45c611cc2efae59c4aa8c8263e3bceb6eb1129bf09684aac2a47cab1004071eb",
}
COUNTS = (3316, 835181, 1177, [418458, 416723])


def verify_saved(inputs, rows, spec, expected=None):
    import torch

    paths = list(inputs.rglob(NAME))
    prior, = [p for p in paths if p.parent.name == "real_diffusion"]
    anchor, = [p for p in paths if p.parent.name == "real_diffusion_continue"]
    for path, hashes in [(prior, ANCILLARY), (anchor, V4)]:
        for name, digest in hashes.items():
            if sha(path.with_name(name)) != digest:
                raise ValueError(f"Saved companion changed {name}")
    if (sha(prior) != ORIGIN or sha(anchor) != V4_SHA256
            or (expected is not None and expected != V4_SHA256)):
        raise ValueError("Checkpoint hash mismatch")
    for name, digest in V2.items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"v2 contract changed {name}")
    progress = json.loads(anchor.with_name("progress.json").read_text())
    old = torch.load(prior, map_location="cpu", weights_only=True)
    ck = torch.load(anchor, map_location="cpu", weights_only=True)
    if (old["spec"] != spec or ck["spec"] != spec or ck["origin"] != ORIGIN or
            ck["runtime"] != progress["runtime"] or ck["epoch"] or ck["cursor"] != 97 or
            position(rows, 97) != COUNTS or ck["step"] != 3316 or ck["rank_samples"] != COUNTS[3] or
            ck["decoded_issues"] or ck["curve"] or not ck["scaler"]["scale"] > 0 or
            ck["sum_loss"]/835181 != progress["mean_loss"] or len(ck["rng"]) != 2 or
            not all(torch.equal(v, ck["stats"][k]) for k,v in old["stats"].items())):
        raise ValueError("Checkpoint state incompatible with Step 3316")
    coverage = np.loadtxt(anchor.with_name("coverage.csv"), skiprows=1, delimiter=",", dtype=np.int64)
    passes = np.arange(4367) < 1177
    used = passes*rows["sizes"]
    want = np.column_stack((rows["ep"], passes, used, used*rows["views"].all(1),
                            used[:, None]*rows["views"]))
    if not np.array_equal(coverage, want):
        raise ValueError("Prefix coverage or camera mask changed")
    return ck, anchor


def audit(inputs, rows, expected=None):
    import torch
    from phase09_real_models import RealPolicy

    spec = dict(kind="diffusion", revision=REVISION, batch=256, seed=43, fps=30,
                tasks=rows["vocab"], axes=rows["names"], count=4367, frames=2465943, source=V2)
    ck, path = verify_saved(inputs, rows, spec, expected)
    net = RealPolicy("diffusion", len(rows["vocab"]))
    net.load_state_dict(ck["model"], strict=True)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    opt.load_state_dict(ck["optimizer"])
    if len(opt.state) != len(list(net.parameters())) or any(v["step"].item() != 3316 for v in opt.state.values()):
        raise ValueError("AdamW state mismatch")
    record = dict(sha256=sha(path), epoch=ck["epoch"], step=ck["step"], cursor=ck["cursor"],
                  optimizer_states=len(opt.state), lr=opt.param_groups[0]["lr"],
                  scaler=ck["scaler"]["scale"], sum_loss=ck["sum_loss"],
                  rng_sizes=[[len(v) for v in r] for r in ck["rng"]],
                  rows=COUNTS[1], episodes=COUNTS[2], samples=ck["rank_samples"],
                  blocks=len(rows["spans"]), first_files=rows["sources"][1177])
    print("Read-only checkpoint audit", record, flush=True)
    return record


def inspect_cpu():
    from phase09_real_stream import read_rows
    record = audit(Path("/kaggle/input"), read_rows())
    Path("anchor.json").write_text(json.dumps(record, indent=2))


def pin_inputs():
    """Verify numbered CPU outputs before launching either DDP rank in a manual Draft."""
    from phase09_vault_codec import combined, load_timeline
    inputs = Path("/kaggle/input")
    entries, paths = combined(inputs, lambda n: print("CACHE_INDEX", n, flush=True))
    print("CACHE_TIMELINE", flush=True)
    rows = load_timeline(paths["timeline.npz"])
    anchors = {json.loads(p.read_text())["sha256"] for p in inputs.rglob("anchor.json")}
    if anchors and anchors != {V4_SHA256}:
        raise ValueError("Conflicting checkpoint audits")
    print("01 v1에 기록된 SHA-256으로 Step 3316 체크포인트를 확인합니다.", flush=True)
    print("CACHE_ANCHOR", flush=True)
    record = audit(inputs, rows, next(iter(anchors), None))
    spec = dict(frames=2465943, checkpoint=record["sha256"],
                index={k:v[1] for k,v in entries.items()
                       if k == "timeline.npz" or k.startswith("rgb-part-")},
                entries=hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest())
    Path(__file__).with_name("vault-contract.json").write_text(json.dumps(spec, sort_keys=True))
    print("캐시 목록 확인 완료 · 289/289 블록 · 2,465,943 프레임 · 4,367 에피소드")
