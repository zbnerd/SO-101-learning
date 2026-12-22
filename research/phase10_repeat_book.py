"""Reconstruct Mix-Repeat signatures and build two disjoint read-only CPU checks."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from phase09_adapt_archive import source
from phase10_screen_saved import collect,check
from phase10_screen_book import OUT,PAIRED,repeats,load,digest,create,IO,VISION_INPUTS,YOLO,SETUP

ROOT=OUT/"mix-repeat-v2"
SEEDS=(804,805)


def configs():
    with TemporaryDirectory() as name:
        repeats(Path(name))
        _,cells=source(Path(name))
    assert sha256(json.dumps(cells).encode()).hexdigest()==load(OUT/"mix-repeat/run.json")["source"]
    line,=[c.splitlines()[0] for c in cells if c.startswith("config=")]
    base=ast.literal_eval(line.split("=",1)[1])
    plan=[]
    for seed in SEEDS:
        for parent,values in (("common",(90,75,50,25)),("full",(75,50,25))):
            for pct in values:
                for dr in ((0,1) if (parent,pct)==("common",50) else (1,)):
                    tag=f"screen_{parent}_{pct:03d}_{dr}_s{seed}"
                    i=len(plan)
                    plan.append(dict(base,seed=seed,kind=tag,init=parent,ratio=pct,dr=dr,offset=i*125,
                                     all_steps=2000,sequence=f"{i+1}/16 · 이후 {15-i}개 · {tag}"))
    return plan


def audit():
    meta=load(ROOT/"run.json")
    assert meta["version"]==2 and meta["count"]==97 and meta["source_equal_to_v1"]
    assert all(digest(ROOT/k)==v for k,v in meta["collected"].items())
    records={}
    for cfg in configs():
        tag=cfg["kind"]
        file=ROOT/("rpl_"+tag)/"progress.json"
        assert file.relative_to(ROOT).as_posix() in meta["collected"]
        p=load(file)
        check(p,cfg)
        records[tag]=p
    assert len(records)==16 and sum(p["step"] for p in records.values())==2000
    return records


def draft(folder,seed):
    assert seed in SEEDS
    suffix=f"_s{seed}"
    hashes={k:digest(ROOT/("rpl_"+k)/"progress.json") for k in audit() if k.endswith(suffix)}
    cfg=dict(version=2,progress=hashes,paired=[k+suffix for k in PAIRED],repeat_seed=seed,
             review=load(OUT/"real-labels/quality.json")["review"],
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in ("mix-repeat/2","real-labels/1","mix-bank/1")]
    create(folder,f"repeat-{seed}",cfg,IO+["phase10_rpl_field","phase10_full_shift",
           "phase10_rpl_receipt","phase10_mix_receipt"],inputs,YOLO,setup=SETUP,
           title=f"혼합 반복 {seed} · 가중치 대조, 실물 검토와 무작위화 짝 비교")


if __name__=="__main__":
    work=Path(sys.argv[1])
    collect(work,"mix-repeat")
    for seed in SEEDS:
        draft(work/f"repeat-{seed}",seed)
