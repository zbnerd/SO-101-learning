"""Read-only analysis of 9y records. No measurements are returned to training code."""
from collections import defaultdict,Counter
from pathlib import Path
import json
from hashlib import sha256
from phase10_rpl_notebook import BASE,OUT,ROOT,R,PREVIOUS,FIG,save,digest
from phase09_gates_cpu import read,write


def iou(a,b):
    area=lambda r:max(0,r[2]-r[0])*max(0,r[3]-r[1])
    both=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return both/max(1,area(a)+area(b)-both)


def audit():
    jobs=sorted(PREVIOUS.glob("y-final-*"))
    choices=defaultdict(list)
    rows=[]
    hashes={}
    for job in jobs:
        for key in ("choices","trials","requests"):
            path=job/(key+".csv")
            hashes[str(path.relative_to(ROOT))]=digest(path)
        rows.extend(read(job/"trials.csv"))
        for c in read(job/"choices.csv"):
            choices[c["track"]].append(c)
    assert len({r["track"] for r in rows})==len(rows)==840
    by_seed=defaultdict(dict)
    for r in rows:
        by_seed[r["seed"]][r["policy"]]=r
    assert len(by_seed)==120 and all(len(b)==7 and len({(x["scene"],x["initial"]) for x in b.values()})==1
                                     for b in by_seed.values())
    totals={p:sum(int(x[p]["complete"]) for x in by_seed.values()) for p in "ABG"}
    assert totals==dict(A=45,B=53,G=53)
    stages=[]
    for group in ("narrow","cube","bin","both"):
        panel=[x["G"] for x in by_seed.values() if x["G"]["group"]==group]
        stages.append(dict(group=group,n=len(panel),zero=sum(int(r["steps"])==0 for r in panel),
            **{k:sum(int(r[k]) for r in panel) for k in ("first_bin","select_ok","plan","hold","complete")}))
    write(OUT/"prior_stages.csv",stages)
    moved=[x["G"] for x in by_seed.values() if x["G"]["group"] in ("bin","both") and int(x["G"]["select_ok"])]
    rejected=[r for r in moved if r["reason"]=="approach_tamp_unverified"]
    summary=[]
    matches=[]
    for r in rejected:
        records=choices[r["track"]]
        assert len(records) in (6,12)
        a,b=records[:6],records[6:]
        assert len(set(x["reason"] for x in a))==1
        summary.append(dict(seed=r["seed"],group=r["group"],track=r["track"],first=a[0]["reason"],
                            attempted=len(a),retry=len(b),selected=sum(int(x["selected"]) for x in records)))
        for i,y in enumerate(b):
            x=a[i]
            assert int(x["rank"])==i and int(y["rank"])==i+6
            matches.append(dict(track=r["track"],i=i,first=x["reason"],second=y["reason"],
                        **{key:int(x[key]==y[key]) for key in ("yaw","roll","width","score","reason")},
                        both_roll_present=int(bool(x["roll"] and y["roll"])),new_selection=int(y["selected"])))
    write(OUT/"prior_stops.csv",summary)
    write(OUT/"prior_pairs.csv",matches)
    # Frozen detector outputs. Do not reconstruct scores discarded before logging.
    observations=read(PREVIOUS/"y-probe/detect.csv")
    historical={int(x["seed"]) for x in read(ROOT/"results/phase09-gates-v1/seeds.csv")}
    diagnostics=[]
    for x in observations:
        if x["method"] not in ("Ft","F","G") or int(x["seed"]) not in historical:
            continue
        obj,=[g for g in json.loads(x["gt"]) if g["name"]=="block"]
        boxes=json.loads(x["pred"])
        same=[b for b in boxes if b[5]==obj["cls"]]
        aligned=[b for b in boxes if iou(b,obj["box"])>=.5]
        above=[b for b in aligned if b[4]>=float(x["cutoff"])]
        diagnostics.append(dict(seed=x["seed"],method=x["method"],cutoff=x["cutoff"],predictions=len(boxes),
            aligned_above=len(above),aligned_labels="|".join(str(int(b[5])) for b in above),
            same_above=sum(b[4]>=float(x["cutoff"]) for b in same),same_localized=sum(b[5]==obj["cls"] for b in aligned),
            best_p_on_cube=max((b[4] for b in aligned if b[5]==obj["cls"]),default=0),
            cube_predictions=len(same),overlap_any=len(aligned),best_cube=max((iou(b,obj["box"]) for b in same),default=0),
            best_any=max((iou(b,obj["box"]) for b in boxes),default=0),matched=x["cube_hit"]))
    write(OUT/"prior_detectors.csv",diagnostics)
    detector={}
    for m in ("F","Ft","G"):
        subset=[r for r in diagnostics if r["method"]==m]
        assert len(subset)==120
        detector[m]=dict(with_cube=sum(x["cube_predictions"]>0 for x in subset),
                         overlap=sum(x["overlap_any"]>0 for x in subset),
                         localized_cube=sum(r["same_localized"]>0 for r in subset),
                         aligned_above_scenes=sum(r["aligned_above"]>0 for r in subset),
                         aligned_above_classes=Counter(k for r in subset for k in r["aligned_labels"].split("|") if k),
                         hit=sum(int(x["matched"]) for x in subset))
    for path in [PREVIOUS/"freeze.json",PREVIOUS/"y-probe/detect.csv",*(R/f"phase09_{k}.py" for k in (
                 "carry_bin","carry_plan","gates_chain","pitch_search","pitch_ycontrol","pitch_yworld","sight_motion"))]:
        hashes[str(path.relative_to(ROOT))]=digest(path)
    result=dict(base=BASE,usage="diagnosis and regression only",totals=totals,stages=stages,detectors=detector,
        confirmed=len(moved),rejected=len(rejected),causes=Counter(r["first"] for r in summary),retried=len(matches),
        same={k:sum(r[k] for r in matches) for k in ("yaw","roll","width","score","reason","both_roll_present","new_selection")})
    save(OUT/"baseline.json",dict(**result,sha256=hashes))
    print(result)


if __name__=="__main__":
    audit()
