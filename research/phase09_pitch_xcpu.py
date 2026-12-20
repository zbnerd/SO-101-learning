"""9x separate private CPU study. Never ingest the 9v/w test outcomes into qualification."""
from pathlib import Path
from collections import Counter
import json
import sys
from phase09_pitch_cpu import (OUT as PITCH, OLD, ROOT, R, FILES, fresh, hashes, save, load, read,
                                digest, notebook, rename)
from phase09_pitch_freeze import unsafe
from phase09_pair_protocol import JOBS

OUT=ROOT/"results/phase09-fusion-v1"
BASE="bcf1463dbee0d7c60a989b646ae4923f697b8369"
OLD_ARMS="ACEGH"
NEW_ARMS="IJKL"
MODS="pitch_xbounds pitch_xcontrol pitch_xshape pitch_xstudy pitch_xroll".split()
MULTI="gates_axes gates_graph tamp tamp_graph pitch_negative pitch_space pitch_sensing pitch_xshape".split()


def sources():
    return hashes()|{f"phase09_{k}.py":digest(R/f"phase09_{k}.py") for k in [*MODS,*MULTI]}


def scenes(base):
    return [[base+100*level+n,level] for n in range(10) for level in range(11)]


def probes():
    old=read(OLD/"seeds.csv")
    match=[next(x for x in old if x["reason"]==k) for k in
           ("target_scene","bin_occluded","approach_ik","approach_initial_interference","plan_budget")]
    return [dict(seed=int(r["seed"]),group=r["group"],scene=r["scene"]) for r in match]+[
          x for x in load(PITCH/"development.json")["jobs"]["development"]
          if x["seed"] in (3982000,3982001,3984000,3984001)]


def registered(path,config):
    if path.exists():
        raise FileExistsError(path)
    save(path,dict(base=BASE,sources=sources(),**config))
    return path


def protocol(job):
    key="shadow" if job=="x-shapes" else "development" if job=="x-dev" else "freeze"
    path=OUT/(key+".json")
    if path.exists():
        spec=load(path)
        assert spec["sources"]==sources()
        assert job in ("x-shapes","x-multi") or job in spec["jobs"]
        return path
    if job=="x-shapes":
        return registered(path,dict(scenes=scenes(3970000),probes=probes(),labels=list(NEW_ARMS),
            geometry=list("ABCDEFGHIJK"),permit_dispatch=False,
            rule=dict(unsafe=0,omitted_external_objects=0,commands=0,physical_risk=0,required_dev_success=1,
                      method="shadow shapes never eligible for physical dispatch",hz=[600,30],deadline_s=30)))
    if job!="x-dev":
        raise ValueError("Freeze first")
    assert load(OUT/"shadow.json")["sources"]==sources()
    s=OUT/"x-shapes"
    results=read(s/"shadow.csv")
    assert len(results)==60+2*len(probes()) and all(int(x["issued"])==0 for x in results)
    assert not any(int(x["danger"]) for x in results if x["policy"]=="guard")
    prior=load(PITCH/"freeze.json")
    assert prior["sources"]==hashes()
    accepted={k:prior["eligibility"][k] for k in OLD_ARMS}
    for k in NEW_ARMS:
        rows=[x for x in results if x["policy"]==k and x["case"]!="regression"]
        assert len({x["case"] for x in rows})==len(rows)==14
        danger=sum(int(x["danger"]) for x in rows)
        accepted[k]=dict(controls=len(rows),danger=danger,**{"pass":not danger})
    keep=[k for k in NEW_ARMS if accepted[k]["pass"]]
    assert keep
    # 'L' in old development meant lift-only. It cannot be shared with hierarchical 9x L.
    common=[dict(x,arms=keep) for x in load(PITCH/"development.json")["jobs"]["development"]]
    common.extend(dict(seed=int(x["seed"]),group=x["group"],scene=x["scene"],split="regression",arms=keep)
                  for x in read(OLD/"seeds.csv") if x["reason"] in ("plan_budget","approach_initial_interference"))
    assert len(common)==30
    extra=[dict(x,split="validation") for x in fresh(4051000,1)]
    check_disjoint(common+extra,prior)
    return registered(path,dict(labels=list(OLD_ARMS)+keep,eligibility=accepted,jobs={job:common+extra},
        reused=digest(PITCH/"development/trials.csv"),negative=digest(s/"shadow.csv"),
        rule=load(OUT/"shadow.json")["rule"]))


def check_disjoint(new,prior):
    for key in ("seed","scene"):
        vals={x[key] for x in new}
        assert len(vals)==len(new)
        assert vals.isdisjoint({x[key] for items in prior["jobs"].values() for x in items})


def development():
    config=load(OUT/"development.json")
    assert config["sources"]==sources()
    old=PITCH/"development/trials.csv"
    assert digest(old)==config["reused"]
    return read(OUT/"x-dev/trials.csv")+[r for r in read(old) if r["policy"] in OLD_ARMS and r["split"]=="validation"]


def freeze():
    from phase09_pitch_stats import pool_rows
    samples=development()
    dev=load(OUT/"development.json")
    val=[r for r in samples if r["split"]=="validation"]
    pool=pool_rows(val,dev["labels"])
    assert len(pool)==12
    gates=dev["eligibility"]
    for k in dev["labels"]:
        runs=[r for r in samples if r["policy"]==k]
        risk=sum(unsafe(r) or (int(r["select_ok"]) and not int(r["selected"]) and int(r["issued"])>0) for r in runs)
        ok=sum(int(r["complete"]) for r in runs if r["split"]=="validation")
        gates[k].update(risk=risk,complete=ok,n=len(runs),**{"pass":bool(gates[k]["pass"] and not risk and ok)})
    labels=[k for k in dev["labels"] if gates[k]["pass"]]
    print(gates)
    assert "A" in labels and set(labels).intersection(NEW_ARMS)
    new=fresh(4061000,30)
    check_disjoint(new,load(PITCH/"freeze.json"))
    check_disjoint(new,dev)
    jobs={}
    for j in range(3):
        part=[x for i,x in enumerate(new) if (i//8)%3==j]
        assert Counter((x["group"],x["seed"]%2) for x in part)=={(k,v):5 for k in JOBS for v in range(2)}
        jobs["x-final-"+chr(97+j)]=part
    volume=max(int(r["size"]) for r in read(OUT/"x-dev/receipts.csv"))*len(labels)*40
    assert volume<12_000_000_000,volume
    return registered(OUT/"freeze.json",dict(jobs=jobs,labels=labels,eligibility=gates,scenes=scenes(4110000),
              rule=dev["rule"],validation=digest(OUT/"x-dev/trials.csv"),estimate_peak_bytes=volume,
              primary="complete",contrasts=["HI","IJ","JK","KL"],shared_fixtures=True,retain_all=True,
              geometry=list("ABCDEFGHIJK"),multi="planning only, no actuator",train=False))


def create(base,folder,job):
    path=protocol(job)
    data=folder.parent/("config-"+job)/"allocation.json"
    data.parent.mkdir(parents=True,exist_ok=True)
    data.write_bytes(path.read_bytes())
    config=data.with_name("records.json")
    save(config,dict(commit=BASE,source={"allocation.json":digest(data)},environment=load(OLD/"records.json")["environment"]))
    names=FILES+["pitch_roll","pitch_xcontrol","pitch_xbounds"]
    if job in ("x-shapes","x-multi"):
        prog="phase09_pitch_xstudy"
        names+=MULTI+["pitch_xroll"]
    else:
        prog="phase09_pitch_xroll"
    paths=[R/("phase09_"+name+".py") for name in dict.fromkeys(names)]
    sources=["geekdele/so101-gates-holdout/1"] if job=="x-shapes" else []
    notebook(base,folder,job,prog,[*paths,data,config],sources)
    rename(folder,job)
    file=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(file)
    book["cells"][0]["source"]="# 9x · "+job+"\n동결 제어기와 형상 검사 비교. 진단용 정답과 실제 명령을 분리한다."
    file.write_text(json.dumps(book,ensure_ascii=False,separators=(",",":")))
    print(file,file.stat().st_size)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
