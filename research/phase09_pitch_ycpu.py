"""9y. Isolated private CPU workloads. No 9x holdout measurements enter development."""
import ast
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zlib

from phase09_pair_protocol import JOBS
from phase09_pitch_cpu import (FILES, OLD, OUT as PITCH, R, ROOT, digest, fresh, load, notebook,
                               read, rename, save)
from phase09_pitch_xcpu import OUT as FUSION, MULTI, check_disjoint, sources as inherited
from phase09_pitch_freeze import unsafe

OUT = ROOT/"results/phase09-redesign-v1"
FIG = ROOT/"figures/phase09/redesign"
BASE = "40bc2c291cf00f455a98f2f684bf3143ad62433b"
CORE = FILES + "pitch_roll pitch_xcontrol pitch_xbounds pitch_xroll pitch_yworld pitch_ycontrol".split()
DIAG = MULTI + ("pitch_yblind pitch_ydetect pitch_ycapture gates_vision multiscore yolo multiyolo detection_scenes").split()
POLICIES = list("CDEFG")


def sources():
    return inherited() | {p.name: digest(p) for p in (R/f"phase09_{x}.py" for x in [*CORE,*DIAG,"pitch_yroll"])}


def probe_sources():
    # 9y-probe v1 never dispatched. Verify its exact revision before reusing the negative trials.
    filename="phase09_pitch_ycontrol.py"
    text=(R/filename).read_bytes()
    assert text.count(b"confirm_auxiliary_views(")==3
    original=text.replace(b"confirm_auxiliary_views(",b"confirm(")
    return sources() | {filename:sha256(original).hexdigest()}


def allocate(job):
    if job=="y-check":
        return OUT/"challenge.json"
    return OUT/("probe.json" if job=="y-probe" else "development-v2.json" if job=="y-dev" else "freeze.json")


def register(job, **values):
    file = allocate(job)
    if file.exists():
        raise FileExistsError(file)
    save(file, dict(base=BASE, sources=sources(), **values))
    return file


def unique(rows):
    found = {}
    for r in rows:
        seed = int(r["seed"])
        item = dict(seed=seed, group=r["group"], scene=r["scene"])
        assert found.setdefault(seed, item)==item
    return list(found.values())


def verify_disjoint(rows):
    for path in (PITCH, FUSION):
        check_disjoint(rows, load(path/"freeze.json"))


def probe():
    old = unique(read(OLD/"seeds.csv"))
    blind = unique(r for file in sorted(OLD.glob("final-*/trials.csv")) for r in read(file)
                   if r["reason"] in {"blind_zone","blind_sweep"})
    dev = load(FUSION/"development.json")["jobs"]["x-dev"]
    extra = [r for r in dev if r["seed"]==4054000]
    legacy = [r for r in old if r["seed"] in (3803004,3804017,3804004,3802026)]
    assert len(blind)==45 and len(extra)==1 and len(legacy)==4
    new = fresh(4131000,2)
    poses = unique(blind+legacy+extra+new)
    detect = unique(old+extra+new)
    verify_disjoint(unique(poses+detect))
    return register("y-probe", blind=poses, detect=detect, candidates=POLICIES, dispatch=False,
                    validation=new, regression=unique(legacy+extra),
                    rule=dict(unsafe=0, commands=0, risk=0, minimum_complete=1,
                              hz=[600,30], limit=30, frozen_baseline="9x J", train=False,
                              retain_all=True, goals=dict(complete=79,both=9,confirm=.9,reduction=.5)))


def development():
    spec = load(allocate("y-probe"))
    assert spec["sources"]==probe_sources()
    veto = OUT/"y-probe/safety.csv"
    trials = read(veto)
    assert len(trials)==14*len(POLICIES) and all(r["issued"]=="0" for r in trials)
    gates = {k:dict(source=label,**{"pass":True}) for k,label in zip("AB",("9s H","9x J"))}
    for key in POLICIES:
        negative = [x for x in trials if x["policy"]==key]
        assert len(set(x["case"] for x in negative))==len(negative)==14
        rejected = [x["case"] for x in negative if int(x["danger"])]
        gates[key] = dict(controls=14,danger=rejected,**{"pass":not rejected})
    labels = [key for key in gates if gates[key]["pass"]]
    assert len(labels)>2, gates
    rows = [dict(x,split=s) for s in ("validation","regression") for x in spec[s]]
    verify_disjoint(rows)
    original=load(OUT/"development.json")
    assert original["sources"]==spec["sources"] and original["jobs"]=={"y-dev": rows}
    assert gates==original["eligibility"] and labels==original["labels"] and spec["rule"]==original["rule"]
    assert digest(veto)==original["safety"] and digest(allocate("y-probe"))==original["probe"]
    return register("y-dev", previous=digest(OUT/"development.json"),
                    fix="v1 Observer.confirm shadowed FSM placement confirmation. Rename auxiliary-view method only.",
                    jobs={"y-dev":rows},labels=labels,eligibility=gates,rule=spec["rule"],
                    probe=digest(allocate("y-probe")),safety=digest(veto))


def freeze():
    from phase09_pitch_stats import pool_rows
    spec = load(allocate("y-dev"))
    assert spec["sources"]==sources() and spec["safety"]==digest(OUT/"y-probe/safety.csv")
    rows = read(OUT/"y-dev/trials.csv")
    gates = spec["eligibility"]
    assert len(pool_rows(rows,spec["labels"]))==len(spec["jobs"]["y-dev"])
    for key in spec["labels"]:
        selected = [x for x in rows if x["policy"]==key]
        risk = sum(unsafe(x) or (int(x["select_ok"]) and not int(x["selected"]) and int(x["issued"])>0)
                   for x in selected)
        val = [r for r in selected if r["split"]=="validation"]
        assert Counter(r["group"] for r in val)=={k:2 for k in JOBS}
        ok = sum(int(x["complete"]) for x in val)
        gates[key].update(n=len(selected),risk=risk,complete=ok,**{"pass":bool(ok and not risk)})
    labels = [k for k in spec["labels"] if gates[k]["pass"]]
    print(gates)
    assert labels[:2]==["A","B"] and len(labels)>2
    new = fresh(4141000,30)
    verify_disjoint(new)
    check_disjoint(new,spec)
    jobs = {}
    for j,suffix in enumerate("abc"):
        part = [x for i,x in enumerate(new) if (i//8)%3==j]
        assert Counter((x["group"],x["seed"]%2) for x in part)=={(k,v):5 for k in JOBS for v in range(2)}
        jobs["y-final-"+suffix] = part
    volume = max(int(r["size"]) for r in read(OUT/"y-dev/receipts.csv"))*len(labels)*40
    assert volume<12_000_000_000,volume
    return register("y-final-a",jobs=jobs,labels=labels,eligibility=gates,rule=spec["rule"],
                    estimate_peak_bytes=volume, validation=digest(OUT/"y-dev/trials.csv"),
                    primary="complete", contrasts=["AB","BC","CD","CE","CF","CG","AG","BG"],
                    shared_fixtures=True,retain_all=True,train=False)


def collect(folder, job):
    import phase09_pitch_collect as collect
    raw = folder/(job+"out")
    assert load(raw/"runtime.json")["allocation"]==digest(allocate(job))
    if job=="y-probe":
        spec = load(allocate(job))
        for name, group, n in (("blind","blind",14),("detect","detect",11),("tracking","detect",24),("oracle","detect",10)):
            table = read(raw/(name+".csv"))
            assert Counter((int(row["seed"]), row["scene"]) for row in table)=={
                (x["seed"],x["scene"]):n for x in spec[group]}
            assert all(row.get("dispatch",row.get("dispatched"))=="0" for row in table)
        assert all(x["issued"]=="0" for x in read(raw/"safety.csv"))
        files=set((raw/"files.txt").read_text().splitlines())
        for x in read(raw/"detect.csv"):
            if x["method"]=="A":
                for source in ("sensor","teacher"):
                    assert f"y_{source}/{x['seed']}.npz" in files and len(x[source+"_sha256"])==64
                assert int(x["observations"])==23 and int(x["array_keys"])>=int(x["distinct"])
        assert all(f"yblind_teacher/{x['seed']}.npz" in files for x in spec["blind"])
    if job=="y-check":
        spec=load(allocate(job))
        items=read(raw/"restored.csv")
        assert len(items)==len(spec["inputs"]) and {x["seed"] for x in items}==set(spec["inputs"])
        assert all(x["issued"]=="0" and x["verified"]=="1" for x in items)
        records=read(raw/"challenges.csv")
        assert Counter((x["seed"],x["case"]) for x in records)=={
            (x["seed"],name):1 for x in items if int(x["eligible"]) for name in spec["cases"]}
        assert all(x["issued"]=="0" for x in records)
    if job=="y-audit":
        collect.audit_proof(OUT,raw)
    with patch.object(collect,"allocation",allocate),patch.object(collect,"FIG",FIG):
        collect.collect(folder,job,version=2 if job=="y-dev" else 1)


def compact(book):
    # Keep 9y logic visible, compress inherited code cells. Verify every embedded Python import.
    required, names = set(), set()
    for c in book["cells"]:
        src = c["source"]
        if not src.startswith("%%writefile ") or not src.splitlines()[0].endswith(".py"):
            continue
        name = Path(src.splitlines()[0]).name
        code = src.split("\n",1)[1]
        names.add(Path(name).stem)
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.ImportFrom) and node.module:
                required.add(node.module)
            if isinstance(node,ast.Import):
                required.update(v.name for v in node.names)
        if not name.startswith("phase09_pitch_y") and len(code)>4000:
            payload = base64.b64encode(zlib.compress(code.encode(),9)).decode()
            c["source"]=(f"import base64, zlib, hashlib\nblob=zlib.decompress(base64.b64decode({payload!r}))\n"
                         f"assert hashlib.sha256(blob).hexdigest()=={sha256(code.encode()).hexdigest()!r}\n"
                         f"(work/{name!r}).write_bytes(blob)")
    print("Review inherited optional imports",sorted(x for x in required-names if x.startswith("phase0")))


def create(base,folder,job):
    path = allocate(job)
    if not path.exists():
        if job=="y-probe":
            probe()
        elif job=="y-dev":
            development()
        elif job=="y-check":
            from phase09_pitch_ycheck import CASES
            inputs={r["seed"]:r["sensor_sha256"] for r in read(OUT/"y-probe/detect.csv") if r["method"]=="A"}
            assert len(inputs)==129
            register(job,inputs=inputs,check=digest(R/"phase09_pitch_ycheck.py"),
                     cases=CASES,dispatch=False,require_identical=True,allowed_danger=0)
        else:
            raise RuntimeError("Freeze only after development checks")
    spec = load(path)
    assert spec["sources"]==(probe_sources() if job=="y-probe" else sources())
    config = folder.parent/("config-"+job)/"allocation.json"
    sources_in = []
    program = "phase09_pitch_yroll"
    names = CORE[:]
    if job=="y-probe":
        names += DIAG
        sources_in += ["geekdele/so101-phase09-multi-grid/1","geekdele/so101-phase05-yolo-check/1"]
    elif job=="y-check":
        program = "phase09_pitch_ycheck"
        assert digest(R/(program+".py"))==spec["check"]
        names = ["pitch_yworld"]
        sources_in=["geekdele/so101-pitch-y-probe/1"]
    elif job=="y-audit":
        names = [*FILES,"gates_axes","pitch_roll"]
        program = "phase09_pitch_review"
        spec.update(original={k:digest(OUT/k/"trials.csv") for k in spec["jobs"]},
                    receipts={k:digest(OUT/k/"receipts.csv") for k in spec["jobs"]},freeze=digest(path))
        sources_in = [f"geekdele/so101-pitch-{k}/1" for k in spec["jobs"]]
    else:
        assert job in spec["jobs"]
    save(config,spec)
    assert job=="y-audit" or digest(config)==digest(path)
    context = config.with_name("records.json")
    save(context,dict(commit=BASE,source={"allocation.json":digest(config)},environment=load(OLD/"records.json")["environment"]))
    notebook(base,folder,job,program,[*(R/f"phase09_{k}.py" for k in dict.fromkeys(names)),config,context],sources_in)
    rename(folder,job)
    meta = folder/"kernel-metadata.json"
    info = load(meta)
    if job=="y-probe":
        info["model_sources"] = ["ultralytics/yolo11-seg/PyTorch/default/1"]
        save(meta,info)
    file = folder/info["code_file"]
    book = load(file)
    if job=="y-probe":
        for cell in book["cells"]:
            if cell["source"].startswith("%%writefile ") and cell["source"].splitlines()[0].endswith("phase09_pitch_ycontrol.py"):
                cell["source"]=cell["source"].replace("confirm_auxiliary_views(","confirm(")
    compact(book)
    book["cells"][0]["source"]="# 9y · "+job+"\n진단용 정답과 센서 기반 실행을 분리한 비공개 CPU 실험."
    file.write_text(json.dumps(book,ensure_ascii=False,separators=(",",":")))
    print(file,file.stat().st_size)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="collect":
        collect(Path(sys.argv[2]),sys.argv[3])
    else:
        create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
