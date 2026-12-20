"""Rescore development and negative checks from saved data. No threshold is fitted."""
from collections import Counter
import sys
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path

import numpy as np
from phase09_gates_analysis import load,plot,write,save,OUT,FIG


def masks(directory):
    files=sorted((directory/"overlays").glob("380*.npz"))
    assert {p.stem for p in files}=={x["seed"] for x in load("seeds")}
    with ZipFile(FIG/"masks.zip","w",compression=ZIP_DEFLATED) as bundle:
        for f in files:
            with np.load(f,allow_pickle=False) as d:
                assert set(d)=={"A","B","Bt","C","D"}
                assert all(a.shape[1:]==(192,256) and a.dtype==bool for a in d.values())
            bundle.write(f,f.name)


def screen():
    opts=load("controls/options")
    names=list(dict.fromkeys(x["action"] for x in opts))
    cost=[]
    for k in names:
        rows=[r for r in opts if r["action"]==k]
        ok=[r for r in rows if r["status"]=="clear"]
        means={key:np.mean([float(r[key]) for r in ok]) for key in ("rad","ms","min_mm","duration")}
        cost.append(dict(action=k,n=len(rows),passed=len(ok),**means))
    write(OUT/"poses.csv",cost)
    plot("poses","Previewed movements, 55 previous refusals",names,[r["passed"] for r in cost],55,
         "Movements passing safety preview. Execution not implied.")
    witness=load("sweep/witness")
    witness.sort(key=lambda r:(r["stage"],float(r["interval_bound_mm"])))
    plot("intervals","Clearance witness after uncertainty and interval cost",
         [f'{x["stage"]} {x["seed"]}' for x in witness],
         [round(float(x["interval_bound_mm"]),1) for x in witness],25,"mm after margins. Negative means unresolved.",0)
    costsum=Counter(x["case"] for x in load("controls/veto") if x["danger"]=="1")
    save(OUT/"motion.json",dict(poses=cost,invalid_zeros=sum(int(x["invalid_zeros"]) for x in witness),
            veto_alerts=costsum,positive=Counter(x["stage"] for x in witness if x["positive"]=="1")))
    print(cost)


if __name__=="__main__":
    if len(sys.argv)>1:
        masks(Path(sys.argv[1]))
    screen()
