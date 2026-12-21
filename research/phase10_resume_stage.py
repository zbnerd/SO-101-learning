"""Only resume the audited v2 source. Keep recovery code hashes separate from label identity."""
import json
from pathlib import Path
from phase10_full_cache import sha
from phase10_full_label import identity,OUT
from phase10_rpl_train import dump


def stage(work,spec):
    parent=spec["original"]
    for name,digest in spec["sources"].items():
        if sha(work/(name+".py"))!=digest:
            raise ValueError("Changed code "+name)
    for name,h in parent["sources"].items():
        if name!="phase10_full_train" and spec["sources"][name]!=h:
            raise ValueError("Unexpected change to parent data or model")
    paths=[p for p in Path("/kaggle/input").rglob("rpl_full_real/progress.json") if sha(p)==spec["progress"]]
    if not paths:
        raise ValueError("Full-Real v2 Output is missing. Do not restart labeling.")
    src=paths[0].parent
    inv=json.loads((src/"inventory.json").read_text())
    assert len(inv["blocks"])==289 and not inv["test"]
    for k,b in enumerate(inv["blocks"]):
        path=src/"labels"/f"pseudo-{k:03d}.npz"
        if b["block"]!=k or path.stat().st_size!=b["size"] or not path.with_suffix(".json").is_file():
            raise ValueError("Incomplete labels")
    signature=identity([identity(parent),identity([b["digest"] for b in inv["blocks"]])])
    assert signature==spec["receipt"]["signature"] and spec["receipt"]["verified"]
    for slot in spec["receipt"]["slots"]:
        if sha(src/slot["file"])!=slot["sha256"]:
            raise ValueError("Unexpected checkpoint")
    OUT.mkdir(exist_ok=True,parents=True)
    dump(work/"rpl.json",parent)
    dump(work/"recovery.json",spec)
    dump(OUT/"recovery.json",spec)
    print("Full-Real v2 확인 완료 · 저장 Step 16,200 · 자동 라벨 289개 재사용 · 더 최근 저장본 우선")
    return parent
