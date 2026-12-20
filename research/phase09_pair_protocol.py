"""The saved v2 models and a fixed split are frozen before physics evaluation."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from phase09_payload_protocol import fingerprint
from phase09_randomized import HISTORICAL, RESERVED
from phase09_sight_protocol import layout, START
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/phase09-pair-v1"
JOBS = ("narrow","cube","bin","both")
RISK = ("collision","unexpected","wrong","drop","recontact","recontacts")
DEV = list(range(3700000,3700006))


def generate():
    dev = [("narrow",s) for s in DEV]
    test = [(g,3701000+1000*i+j) for i,g in enumerate(JOBS) for j in range(30)]
    seeds = set(s for _,s in dev+test)
    assert len(seeds)==126 and not seeds.intersection(RESERVED)
    scenes = {}
    for group,seed in dev+test:
        with patch.dict(START,{group:seed}):
            scenes[seed]=fingerprint(layout(group,seed))
    assert len(set(scenes.values()))==126
    previous=set()
    historical=set()
    for p in (ROOT/"results").glob("phase*/*.csv"):
        if p.parent==OUT:
            continue
        with p.open() as fp:
            header=fp.readline().strip().split(",")
            if "seed" not in header and "scene" not in header:
                continue
            i=header.index("seed") if "seed" in header else None
            j=header.index("scene") if "scene" in header else None
            for row in csv.reader(fp):
                if i is not None and len(row)>i and row[i].isdigit():
                    previous.add(int(row[i]))
                if j is not None and len(row)>j and len(row[j])==64:
                    historical.add(row[j])
    assert not seeds.intersection(previous) and not historical.intersection(scenes.values())
    weights=[k+"_"+suffix for k in ("bc","act","diffusion")
             for suffix in ("real4367","real34","sim100","transfer17")]
    controllers=["fsm"]+[label+"_jaw" for label in weights]
    for k in ("bc","act","diffusion"):
        controllers.extend([k+"_real4367_lower",k+"_real4367_direct"])
    assert len(controllers)==19
    doc=dict(dev=dev, test=test, regression=[("old",s) for s in HISTORICAL],
             controllers=controllers, scenes=scenes, previous_seeds=len(previous),
             previous_scenes=len(historical), risk=RISK, min_complete=1, max_incidents=0,
             direct="guarded 9n development diagnostic only, also tests approach before lift handoff",
             sources=sha256((OUT/"training.json").read_bytes()).hexdigest())
    (OUT/"protocol.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(len(previous),len(historical),Counter(g for g,_ in test))


if __name__=="__main__":
    generate()
