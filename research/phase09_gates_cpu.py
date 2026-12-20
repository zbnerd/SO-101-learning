"""Assemble the private, offline CPU experiments from the same 9r environment."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from phase09_reflex_cpu import ROOT, OUT as SOURCE, notebook

OUT = ROOT/"results/phase09-gates-v1"
R = ROOT/"research"
FAIL = ("target_scene", "bin_occluded", "bin_uncertain", "target_not_observed")
MOTION = ("approach_initial_interference", "approach_ik", "plan_budget", "no_free_patch", "horizon")


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def save(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def audit():
    events=defaultdict(list)
    scenes=defaultdict(dict)
    for part in "abc":
        d=SOURCE/("final-"+part)
        for e in read(d/"events.csv"):
            events[e["track"]].append(e)
        for x in read(d/"trials.csv"):
            row=scenes[int(x["seed"])]
            assert x["policy"] not in row
            row[x["policy"]]=x
    assert len(scenes)==120 and all(len(v)==4 for v in scenes.values())
    rows=[]
    for s,arms in sorted(scenes.items()):
        assert all(len({a[key] for a in arms.values()})==1 for key in ("scene","initial"))
        f=arms["fsm"]
        ev=events[f["track"]]
        retry=any(e["previous"]=="SELECT_TARGET" and e["event"]=="uncertain_view" for e in ev)
        common=f["reason"] in FAIL
        if common:
            assert all(x["reason"]==f["reason"] and int(x["steps"])==0 for x in arms.values())
        r={k:f[k] for k in ("seed","group","shape","scene","initial","cube_x","cube_y","dest_x","dest_y","steps","reason","plan_status")}
        r.update(common=int(common),review=int(retry),recovered=int(retry and any(e["state"]=="ESTIMATE_POSE" for e in ev)),
                 radial_mm=1000*(float(f["cube_x"])**2+float(f["cube_y"])**2)**.5,
                 chain="|".join(e["state"]+"/"+e["event"] for e in ev))
        r.update({k:v["reason"] or v["stop"] for k,v in arms.items()})
        rows.append(r)
    write(OUT/"seeds.csv",rows)
    info=dict(base="942daa693e7dc3c6614ce9701a5ac9dd9a375f19",trials=sum(map(len,scenes.values())),
              transitions=sum(map(len,events.values())),review=sum(r["review"] for r in rows),
              recovered=sum(r["recovered"] for r in rows),common=sum(r["common"] for r in rows),
              fsm=Counter(r["fsm"] for r in rows),budget=Counter(r["shape"] for r in rows if r["reason"]=="plan_budget"))
    save(OUT/"baseline.json",info)
    print(info)


def create(base, folder, job):
    files=[OUT/"seeds.csv"]
    program="phase09_gates_probe"
    sources=[]
    if job in ("ledger","chain","graph","branch","calibrated","holdout","tilts"):
        files += [R/"phase09_expert.py", R/"phase09_expert_storage.py", OUT/"records.json"]
        if job not in ("ledger","graph"):
            files.append(R/"phase09_gates_ledger.py")
    if job in ("graph","branch","calibrated","holdout"):
        files.extend([R/"phase09_tamp.py",R/"phase09_tamp_graph.py"])
        if job=="graph":
            files.append(R/"phase09_gates_ledger.py")
    if job in ("branch","calibrated","holdout"):
        files.extend([R/"phase09_gates_axes.py",R/"phase09_gates_entry.py"])
        if job=="holdout":
            files.append(OUT/"planning.json")
    if job=="calibrated":
        files.append(OUT/"compress/compression.csv")
        sources.append("geekdele/so101-gates-compress/1")
    if job=="compress":
        files.extend([R/("phase09_expert"+suffix+".py") for suffix in ("","_convert","_pack")])
        sources.extend(["geekdele/so101-gates-chain/2","geekdele/so101-gates-ledger/1"])
    if job=="oracle":
        files.append(OUT/"pixels/audit.csv")
        sources.append("geekdele/so101-gates-pixels/1")
    if job=="tilts":
        files.append(R/"phase09_gates_chain.py")
    if job in ("axes","chain","tilts"):
        files.append(R/"phase09_gates_entry.py")
    if job=="sweep":
        files.append(R/"phase09_gates_paths.py")
    if job!="pixels":
        files.append(R/"phase09_gates_probe.py")
        program="phase09_gates_"+job
    if job in ("branch","calibrated","holdout"):
        program="phase09_gates_graph"
    if job in ("development","controls","regression","reference") or job.startswith("final-"):
        from phase09_gates_protocol import sources as code_hashes
        files.extend([R/("phase09_"+name+".py") for name in ("reflex_sense","reflex_control","reflex_noise","reflex_roll","gates_entry","gates_control")])
        if job in ("controls","reference"):
            files.append(R/"phase09_gates_shadow.py")
            if job=="reference":
                files.extend([R/"phase09_gates_controls.py",OUT/"development.json"])
        else:
            program="phase09_gates_roll"
            plan=OUT/("development.json" if job=="development" else "freeze.json")
            data=json.loads(plan.read_text())
            assert data["sources"]==code_hashes() and job in data["jobs"]
            folder.mkdir(exist_ok=True,parents=True)
            temp=folder.parent/"allocation.json"
            temp.write_text(plan.read_text())
            files.append(temp)
    if job=="vision":
        files.extend([R/("phase09_"+name+".py") for name in ("multiscore","yolo","multiyolo")])
        sources.extend(["geekdele/so101-gates-pixels/1","geekdele/so101-phase09-multi-grid/1","geekdele/so101-phase05-yolo-check/1"])
    notebook(base,folder,job,program,files,sources)
    path=folder/"kernel-metadata.json"
    meta=json.loads(path.read_text())
    if job=="vision":
        meta["model_sources"]=["ultralytics/yolo11-seg/PyTorch/default/1"]
    old=folder/meta["code_file"]
    book=json.loads(old.read_text())
    slug="so101-gates-"+job
    meta.update(id="geekdele/"+slug,title="SO101 Gates "+job.title(),code_file=slug+".ipynb")
    book["cells"][0]["source"]="# 9s · "+job+"\n고정된 9r 비교 환경을 재사용한다. 기준선과 그림자 진단을 분리한다."
    (folder/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    path.write_text(json.dumps(meta,indent=2))
    old.unlink()


if __name__=="__main__":
    if len(sys.argv)==1:
        audit()
    else:
        create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
