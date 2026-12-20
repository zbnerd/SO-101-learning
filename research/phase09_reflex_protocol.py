"""9r-i~m. Prospective selection on development only. Evaluation partition unchanged thereafter."""
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import sys
from unittest.mock import patch

from phase09_pair_protocol import ROOT,JOBS,RESERVED,layout,START,fingerprint
from phase09_pair_collect import read,risk,digest,load,dump
from phase09_reflex_cpu import PAIR,OUT

SINGLE=("slow","random","chunk","drive")
MODELS=("bc","act","diffusion")
SHARDS=["final-"+c for c in "abc"]
PROTO=OUT/"protocol.json"


def lock(path,item):
    if path.exists():
        assert load(path)==item,path
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    dump(path,item)


def protocol():
    held=set()
    fingerprints=set()
    for p in sorted((ROOT/"results").rglob("*.csv")):
        if OUT in p.parents:
            continue
        with p.open() as f:
            header=f.readline().strip().split(",")
            if not {"seed","scene"}.intersection(header):
                continue
            a=header.index("seed") if "seed" in header else None
            b=header.index("scene") if "scene" in header else None
            for row in csv.reader(f):
                if a is not None and len(row)>a and row[a].isdigit():
                    held.add(int(row[a]))
                if b is not None and len(row)>b and len(row[b])==64:
                    fingerprints.add(row[b])
    pair=load(PAIR/"protocol.json")
    groups={"development":[[g,3800000+i*100+j] for i,g in enumerate(JOBS)
                           for j in range(6 if not i else 2)],
            "test":[[g,3801000+i*1000+j] for i,g in enumerate(JOBS) for j in range(30)]}
    scenes={}
    for group,s in groups["development"]+groups["test"]:
        with patch.dict(START,{group:s}):
            fp=fingerprint(layout(group,s))
        assert s not in RESERVED and s not in held and str(s) not in scenes
        assert fp not in fingerprints and fp not in scenes.values() and fp not in pair["scenes"].values()
        scenes[str(s)]=fp
    rule=dict(min_complete=1,max_risk=0,exclude=["D10","B8"],
              rank=["-complete","-strict_complete","fraction_changed","policy"],
              single="one per method family and model, B1 uses 804 only (805/806 diagnostic)",
              validation="same new 12 per candidate, combinations of eligible A+D, B+C or C+D",
              final="one candidate per model plus independent classical baseline")
    lock(PROTO,dict(**groups,scenes=scenes,rule=rule,prior={name:digest(PAIR/name)
                    for name in ("protocol.json","freeze.json","weights.json")},
                    count_seeds=len(held),count_scenes=len(fingerprints)))
    print("Verified non-overlap",len(held),len(fingerprints),len(scenes))


def screen(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["policy"]].append(r)
    results={}
    for label,arm in grouped.items():
        def count(k):
            return sum(int(r.get(k) or 0) for r in arm)
        unsafe=sum(risk(r) or r["reason"].startswith(("close_","motion_")) or
                   float(r["peak_pad_n"])>12 for r in arm)
        diagnostic=any(k in label.split("_") for k in ("D10","B8","B1b","B1c"))
        results[label]=dict(n=len(arm),complete=count("complete"),strict=count("strict_complete"),
                            risk=int(unsafe),intervention=count("interventions")/max(1,count("decisions")),
                            accepted=not diagnostic and not unsafe and count("complete")>=1)
    return results


def best(results,model):
    def order(k):
        f=results[k]
        return -f["complete"],-f["strict"],f["intervention"],k
    return min((k for k,v in results.items() if v["accepted"] and k.startswith(model+"_")),
               key=order,default=None)


def study(stage,labels,sets,selection):
    rules=load(PROTO)
    assert all(digest(PAIR/f)==value for f,value in rules["prior"].items())
    assert len(labels)==len(set(labels)) and labels
    doc=dict(labels=labels,jobs=sets,selection=selection,protocol=digest(PROTO),
             scenes={str(s):rules["scenes"][str(s)] for pairs in sets.values() for g,s in pairs},
             source={k:digest(Path(__file__).with_name("phase09_reflex_"+k+".py"))
                     for k in ("roll","sense","noise","control")})
    for job in sets:
        lock(OUT/job/"study.json",doc)
    print(stage,labels,list(sets))


def validation(job):
    assert job in SINGLE
    rows=read(OUT/job/"trials.csv")
    assert {int(r["seed"]) for r in rows}==set(range(3700000,3700006))
    selection=screen(rows)
    picked=[k for model in MODELS if (k:=best(selection,model))]
    lock(OUT/job/"screen.json",selection)
    if picked:
        stage="check-"+job
        study(stage,picked,{stage:load(PROTO)["development"]},selection)


def combine():
    selections={}
    for job in SINGLE:
        first=load(OUT/job/"screen.json")
        if any(r["accepted"] for r in first.values()):
            stage="check-"+job
            validated=screen(read(OUT/stage/"trials.csv"))
            lock(OUT/stage/"screen.json",validated)
            selections.update(validated)
    combos=[]
    for a,b in combinations([k for k,v in selections.items() if v["accepted"]],2):
        model,m=a.split("_")
        other,n=b.split("_")
        if model==other and m[0]+n[0] in ("AD","BC","SC","CD"):
            combos.append(a+"_"+n)
    # Same validation scenes, never change the mapping on independent trials.
    study("joint",["fsm",*combos],{"joint":load(PROTO)["development"]},selections)


def freeze():
    joint=load(OUT/"joint/study.json")
    selection=dict(joint["selection"],**screen(read(OUT/"joint/trials.csv")))
    assert selection["fsm"]["accepted"]
    picked=[k for model in MODELS if (k:=best(selection,model))]
    assert picked
    tasks=load(PROTO)["test"]
    # Balance each job across groups and shapes without duplicating any seed.
    sets={job:[v for j,v in enumerate(tasks) if (j//2)%len(SHARDS)==i] for i,job in enumerate(SHARDS)}
    study("freeze",["fsm",*picked],sets,selection)
    lock(OUT/"freeze.json",load(OUT/SHARDS[0]/"study.json"))


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name in SINGLE:
            validation(name)
        else:
            {"protocol":protocol,"combine":combine,"freeze":freeze}[name]()
