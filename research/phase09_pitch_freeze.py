"""Eligibility only from development. Build a balanced holdout once."""
from collections import Counter
from phase09_pitch_cpu import OUT,save,read,digest,load,risk,hashes,fresh
from phase09_pair_protocol import JOBS


def unsafe(row):
    return bool(risk(row) or row["reason"] in {"collision","sticky","overload","unsafe","lost_grip"}
                or float(row["peak_pad_n"] or 0)>12)


def qualify(dev,rows,veto):
    report={}
    for key in dev["labels"]:
        group=[r for r in rows if r["policy"]==key]
        new=[r for r in group if r["split"]=="validation"]
        assert Counter(x["group"] for x in new)=={k:2 for k in JOBS}
        guard="G" if key in "GH" else "A"
        controls=[r for r in veto if r["policy"]==guard]
        assert len(controls)==26 and len({r["seed"] for r in controls})==26
        hazards=sum(int(r["danger"]) for r in controls)
        incidents=sum(unsafe(r) for r in group)
        successes=sum(int(r["complete"]) for r in new)
        report[key]={"pass":bool(successes and not incidents and not hazards),"risk":incidents,
                     "complete":successes,"guard":guard,"danger":hazards,"controls":len(controls),
                     "review":sum(int(r["look_request"]) for r in controls),
                     "regression":sum(int(r["complete"]) for r in group if r["split"]=="regression")}
    return report


def freeze():
    path=OUT/"freeze.json"
    if path.exists():
        raise FileExistsError(path)
    dev=load(OUT/"development.json")
    assert dev["sources"]==hashes()
    data=OUT/"development"
    rows=read(data/"trials.csv")
    assert len(rows)==98
    gates=qualify(dev,rows,read(data/"veto.csv"))
    print(gates)
    labels=[k for k in "ABCDEFGH" if gates[k]["pass"]]
    if not set("ACGH")<=set(labels):
        raise ValueError("factorial comparison unsafe")
    new=fresh(3991000,30)
    # Groups of two with equal bin shapes. Rotate worker assignment for each group.
    jobs={}
    for j in range(3):
        scenes=[x for i,x in enumerate(new) if (i//8)%3==j]
        assert Counter(r["group"] for r in scenes)=={k:10 for k in JOBS}
        jobs["test-"+chr(97+j)]=scenes
    estimates=read(data/"receipts.csv")
    maximum=max(int(r["size"]) for r in estimates)
    expected=40*len(labels)*maximum
    assert expected<11_000_000_000,expected
    config=dict(base=dev["base"],eligibility=gates,labels=labels,rule=dev["rule"],jobs=jobs,
                validation={k:digest(data/(k+".csv")) for k in ("trials","receipts","veto")},
                estimate_peak_bytes=expected,sources=dev["sources"],primary="complete",
                paired=[["A",k] for k in labels[1:]]+[["B","C"],["C","H"],["G","H"],["C","F"]],
                missing="retain refusals and stops",posthoc="diagnosis only")
    save(path,config)


if __name__=="__main__":
    freeze()
