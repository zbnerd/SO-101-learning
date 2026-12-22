"""Verify the six saved configurations and create the private CPU receipt notebook."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from phase09_adapt_archive import source
from phase10_negative_book import OUT,negative,load,digest,create,IO,VISION_INPUTS,YOLO,SETUP
from phase10_screen_saved import collect,check
from phase10_mix_negative import trials

ROOT=OUT/"mix-negative-v2"


def configs():
    with TemporaryDirectory() as tmp:
        negative(Path(tmp))
        _,cells=source(Path(tmp))
    assert sha256(json.dumps(cells).encode()).hexdigest()==load(OUT/"mix-negative/run.json")["source"]
    line,=[c.splitlines()[0] for c in cells if c.startswith("config=")]
    base=ast.literal_eval(line.split("=",1)[1])
    assert base["scores"]==digest(OUT/"mix-mine/negative_scores.csv")
    for i,spec in enumerate(trials()):
        yield dict(base,**spec,offset=i*125,all_steps=750,
                   sequence=f"{i+1}/6 · 이후 {5-i}개 · {spec['kind']}")


def audit():
    meta=load(ROOT/"run.json")
    assert meta["source_equal_to_v1"] and meta["version"]==2 and meta["count"]==37
    assert all(digest(ROOT/k)==v for k,v in meta["collected"].items())
    records={}
    for cfg in configs():
        tag=cfg["kind"]
        rel=f"rpl_{tag}/progress.json"
        assert rel in meta["collected"]
        p=load(ROOT/rel)
        check(p,cfg)
        records[tag]=p
    assert len(records)==6 and sum(r["step"] for r in records.values())==750
    return records


MODES=("random","hard")


def draft(folder,mode):
    assert mode in MODES
    hashes={k:digest(ROOT/("rpl_"+k)/"progress.json") for k in audit() if k.startswith(f"negative_{mode}_")}
    assert len(hashes)==3
    cfg=dict(version=2,negative_mode=mode,progress=hashes,paired=list(hashes),
             review=load(OUT/"real-labels/quality.json")["review"],
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in ("mix-negative/2","real-labels/1","mix-bank/1")]
    create(folder,f"negative-{mode}",cfg,IO+["phase10_rpl_field","phase10_full_shift",
           "phase10_rpl_receipt","phase10_mix_receipt"],inputs,YOLO,setup=SETUP,
           title=f"음성 선택 {mode} · 저장 모델과 재개본 대조, 실물 검토 및 통 유무 대조")


def probe(folder):
    hashes={k:digest(ROOT/("rpl_"+k)/"progress.json") for k in audit() if k.endswith("_s805")}
    cfg=dict(version=2,progress=hashes,review=load(OUT/"real-labels/quality.json")["review"],
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in ("mix-negative/2","real-labels/1","mix-bank/1")]
    create(folder,"negative-buffers",cfg,IO+["phase10_rpl_field","phase10_full_shift",
           "phase10_rpl_receipt","phase10_negative_probe"],inputs,YOLO,setup=SETUP,
           title="시드 805의 120·125스텝 학습 가중치와 BN 통계 분리 진단")


if __name__=="__main__":
    folder=Path(sys.argv[1])
    collect(folder,"mix-negative")
    probe(folder/"negative-buffers")
    for mode in MODES:
        draft(folder/f"negative-{mode}",mode)
