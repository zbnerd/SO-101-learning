"""Assemble read-only diagnosis jobs separately from the executable candidate bundle."""
from pathlib import Path
import sys
from phase09_pitch_cpu import OLD,BASE,R,OUT,notebook,save,digest,load,rename,hashes


def create(base,folder,job):
    extra=[]
    if job=="sensing":
        mods="gates_probe gates_ledger gates_entry gates_axes gates_graph expert expert_storage tamp tamp_graph pitch_negative"
        sources=["geekdele/so101-gates-"+k+"/1" for k in ("pixels","holdout")]
        extra.append(OLD/"seeds.csv")
    else:
        raise ValueError(job)
    paths=[R/("phase09_"+s+".py") for s in mods.split()]
    source=R/("phase09_pitch_"+job+".py")
    conf=folder.parent/"records.json"
    save(conf,dict(commit=BASE,environment=load(OLD/"records.json")["environment"],
                   source={p.name:digest(p) for p in [*paths,source]}))
    notebook(base,folder,job,source.stem,[*paths,*extra,conf],sources)
    rename(folder,job)


if __name__=="__main__":
    create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
