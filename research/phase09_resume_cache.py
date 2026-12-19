"""Kaggle CPU only. Inspect the saved state and cache only missing media after its cursor."""
import csv
import hashlib
import json
from pathlib import Path

import torch

from phase09_real_media import MEDIA, ROOT, REVISION, acquire
from phase09_real_stream import read_rows
from phase09_real_models import RealPolicy


def inspect():
    inputs = Path("/kaggle/input")
    path, = inputs.rglob("real4367_diffusion_resume.pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    step, cursor = ck["step"], ck["cursor"]
    assert step == 2913 and ck["epoch"] == 0 and ck["sum_loss"] > 0
    net = RealPolicy("diffusion", 1081)
    net.load_state_dict(ck["model"], strict=True)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    opt.load_state_dict(ck["optimizer"])
    assert all(v["step"].item() == step for v in opt.state.values())
    assert len(opt.state) == len(list(net.parameters()))
    assert len(ck["rng"]) == 2 and ck["scaler"]["scale"] > 0
    report = dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  source=ck["spec"]["source"], step=step, cursor=cursor,
                  scale=ck["scaler"]["scale"], lr=opt.param_groups[0]["lr"],
                  optimizer_states=len(opt.state), sum_loss=ck["sum_loss"],
                  rng_sizes=[[len(t) for t in pair] for pair in ck["rng"]])
    print("Checkpoint", report, flush=True)
    rows = read_rows()
    i, j = rows["spans"][cursor]
    assert i == 1004 and rows["starts"][i] == 733728
    n = [int(rows["starts"][b]-rows["starts"][a]) for a,b in rows["spans"]]
    assert sum((m+255)//256 for m in n[:cursor]) == step
    assert sum((m+255)//256 for m in n) == 9793
    with path.with_name("coverage.csv").open() as f:
        coverage = list(csv.DictReader(f))
    assert len(coverage) == 4367
    for k, row in enumerate(coverage):
        assert int(row["episode"]) == rows["ep"][k] and int(row["passes"]) == int(k < i)
        assert int(row["frames"]) == (rows["sizes"][k] if k < i else 0)
    files = list(dict.fromkeys(s[0] for pair in rows["sources"][i:] for s in pair if s))
    roots = [ROOT]+[p.parent for p in inputs.rglob("media_01.json")]
    missing = [p for p in files if not any((r/p).is_file() for r in roots)]
    report.update(first_files=files[:4], first_missing=missing[:4],
                  cursor_episode=i, frames=int(rows["starts"][i]), missing=len(missing))
    print("After cursor", files[:4], missing[:4], flush=True)
    Path("resume_audit.json").write_text(json.dumps(report, indent=2))
    out = Path("/kaggle/working/real_media")
    out.mkdir(exist_ok=True)
    receipt = dict(revision=REVISION, files={})
    for p in missing[:12]:
        acquire(ROOT, p, out/p)
        receipt["files"][p] = MEDIA[p]
        (out/"media_02.json").write_text(json.dumps(receipt, indent=2))
        print("Verified", p, flush=True)


if __name__ == "__main__":
    inspect()
