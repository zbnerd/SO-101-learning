"""Assemble read-only diagnosis jobs separately from the executable candidate bundle."""
from pathlib import Path
import sys
from phase09_pitch_cpu import FILES,OLD,BASE,R,ROOT,OUT,notebook,save,digest,load,rename,hashes


def create(base,folder,job):
    extra=[]
    if job=="sensing":
        mods="gates_probe gates_ledger gates_entry gates_axes gates_graph expert expert_storage tamp tamp_graph pitch_negative pitch_space"
        sources=["geekdele/so101-gates-"+k+"/1" for k in ("pixels","holdout")]
        sources.append("geekdele/so101-pitch-development/1")
        extra.append(OLD/"seeds.csv")
    elif job in ("review","x-audit"):
        mods=" ".join([*FILES,"gates_axes","pitch_roll"])
        root=OUT if job=="review" else ROOT/"results/phase09-fusion-v1"
        ledger=load(root/"freeze.json")
        ledger["original"]={k:digest(root/k/"trials.csv") for k in ledger["jobs"]}
        ledger["receipts"]={k:digest(root/k/"receipts.csv") for k in ledger["jobs"]}
        ledger["freeze"]=digest(root/"freeze.json")
        sources=["geekdele/so101-pitch-"+k+"/1" for k in ledger["jobs"]]
        config=folder.parent/("diagnostic-"+job)/"allocation.json"
        save(config,ledger)
        extra.append(config)
    else:
        raise ValueError(job)
    paths=[R/("phase09_"+s+".py") for s in mods.split()]
    source=R/("phase09_pitch_"+("review" if job=="x-audit" else job)+".py")
    conf=folder.parent/"records.json"
    save(conf,dict(commit=BASE,environment=load(OLD/"records.json")["environment"],
                   source={p.name:digest(p) for p in [*paths,source]}))
    notebook(base,folder,job,source.stem,[*paths,*extra,conf],sources)
    rename(folder,job)


if __name__=="__main__":
    create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
