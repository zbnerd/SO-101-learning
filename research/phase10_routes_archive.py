"""Verify measured 10k recordings, paired conditions and the admission gate."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

import numpy as np

from phase09_adapt_archive import source, digest, read, verify
from phase10_hybrid_baseline import interval, transition, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/phase10-routes-v1"
FIG = ROOT/"figures/phase10/routes"
OLD = ROOT/"results/phase09-adapt-v1"
RISK = ("collision","wrong","unexpected","drop","recontact","recontacts")
FILES = ("runtime.json","trials.csv","events.csv","walls.csv","paths.csv","points.csv","decisions.csv","replay.zip")


def incident(row):
    return any(int(row.get(k) or 0) for k in RISK) or (
        "APPROACH" in row["states"].split("|") and not int(row["selected"]))


def audit(trials):
    dev = set(range(3630001,3630012,2))
    previous = {int(r["seed"]):r for p in sorted(OLD.glob("grid_?_trials.csv")) for r in read(p)
                if r["policy"]=="classical" and r["reason"]=="plan_forecast_lower_link"}
    assert len(previous)==6 and dev.isdisjoint(previous)
    keys = {(int(r["seed"]),r["shape"],r["policy"]):r for r in trials}
    assert len(trials)==len(keys)==48
    assert len(set(r["scene"] for r in trials))==24
    for s in dev|previous.keys():
        group = [r for r in trials if int(r["seed"])==s]
        assert len({tuple(r[k] for k in ("cube_x","cube_y","cube_yaw","dest_x","dest_y","dest_yaw"))
                    for r in group})==1
        for shape in ("square_bin","round_bin"):
            a,b = [keys[s,shape,k] for k in "EK"]
            assert a["group"]==b["group"]==("dev" if s in dev else "old")+"_"+shape
            assert a["initial"] and a["scene"]
            for field in ("initial","scene","lower_state","lower_prefix","close_state","close_prefix"):
                assert a.get(field)==b.get(field)
            if shape=="square_bin" and s in previous:
                for field in ("scene","initial","reason","complete","hold","steps"):
                    assert a[field]==previous[s][field],(s,field)
    pilot = [r for r in trials if int(r["seed"]) in dev and r["policy"]=="K"]
    unsafe = [r["track"] for r in trials if incident(r)]
    passed = [r["track"] for r in pilot if r.get("route_result")=="clear" and int(r["complete"])]
    return dict(development=sorted(dev),regression=sorted(previous),risks=unsafe,
                completed_alternatives=passed,eligible=bool(passed) and not unsafe)


def verify_tracks(trials):
    with ZipFile(FIG/"replay.zip") as z:
        assert set(z.namelist())=={r["track"]+".npz" for r in trials}
        for row in trials:
            if row["policy"]!="K":
                continue
            old, new = [next(r for r in trials if r["track"]==row["track"][:-1]+k) for k in "EK"]
            frames = []
            for r in (old,new):
                with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                    verify(r,f)
                    frames.append(f["command"])
            before, after = frames
            assert len(after)>=len(before)
            assert np.array_equal(before, after[:len(before)]),row["track"]
            if not new.get("route_result")=="clear":
                assert len(before)==len(after)


def jaw_audit():
    rows = []
    with ZipFile(ROOT/"figures/phase09/adapt/grid_a_replay.zip") as z:
        for r in read(OLD/"grid_a_trials.csv"):
            if r["seed"]!="3304003":
                continue
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as d:
                verify(r,d)
                ids = np.flatnonzero(d["state"]=="VERIFY_HOLD")
                row = {k:r[k] for k in ("seed","policy","close_prefix","complete","reason",
                                        "primary","forecast","start_mm","min_mm")}
                if ids.size:
                    i = ids[-1]
                    row.update(frame=int(i),jaw=float(d["q"][i,5]),target=float(d["command"][i,5]),
                               **{"q"+str(j):float(a) for j,a in enumerate(d["q"][i,:5])},
                               **{"truth_"+k:float(a) for k,a in zip("xyz",d["cube"][i,:3])})
                rows.append(row)
    assert len(rows)==8 and len({r["close_prefix"] for r in rows})==1
    write(OUT/"jaw_3304003.csv",rows)


def summarize(trials):
    stats, pairs = [],[]
    for split in ("dev","old"):
        for shape in ("round_bin","square_bin"):
            wins = []
            for policy in "EK":
                a = [r for r in trials if r["group"]==split+"_"+shape and r["policy"]==policy]
                n = len(a)
                win = {r["seed"] for r in a if int(r["complete"])}
                wins.append(win)
                lo,hi = interval(len(win),n)
                stats.append(dict(split=split,shape=shape,policy=policy,n=n,
                      complete=len(win),strict=sum(int(r["strict_complete"]) for r in a),
                      low95=lo,high95=hi,incident=sum(incident(r) for r in a),
                      fallback=sum(bool(r.get("route_result")) for r in a),
                      forecast_clear=sum(r.get("route_result")=="clear" for r in a),
                      median_s=median(float(r["elapsed"]) for r in a)))
            pairs.append(dict(split=split, shape=shape, **transition(*wins)))
        for policy in "EK":
            wins = [{r["seed"] for r in trials if r["policy"]==policy
                     and r["group"]==split+"_"+shape and int(r["complete"])}
                    for shape in ("square_bin","round_bin")]
            pairs.append(dict(split=split,shape=policy+"_square_to_round",**transition(*wins)))
    write(OUT/"summary.csv",stats)
    write(OUT/"pairs.csv",pairs)
    paths = read(OUT/"paths.csv")
    methods = []
    for method,n in Counter(r["method"] for r in paths).items():
        all_rows = [r for r in paths if r["method"]==method]
        feasible = [r for r in all_rows if int(r["planned"])]
        metrics = dict(method=method,n=n,planned=len(feasible),
                      landing=sum(r["landing"]=="clear" for r in feasible),
                      median_ms=median(float(r["plan_ms"]) for r in all_rows))
        if feasible:
            for field in ("path_m","joint_rad","clear_mm","frames","v","a","jerk"):
                metrics[field] = median(float(r[field]) for r in feasible)
        methods.append(metrics)
    write(OUT/"methods.csv",methods)
    wall = read(OUT/"walls.csv")
    gaps = []
    for track in sorted({r["track"] for r in wall}):
        frames = [r for r in wall if r["track"]==track]
        first = next((r for r in frames if r["status"]!="clear"),{})
        stats = dict(track=track,first=first.get("status","clear"),frame=first.get("frame"),
                     sim_s=first.get("sim_s"),counterfactual_contact=sum(int(r["contact"]) for r in frames))
        for body in ("arm","wrist","gripper"):
            k = body+"_mm"
            if k in frames[0]:
                nearest = min(frames,key=lambda r:float(r[k]))
                stats.update({k:nearest[k],body+"_link":nearest[body+"_body"],
                              "first_"+k:first.get(k),"first_"+body+"_link":first.get(body+"_body")})
                # Some queries return exactly 0 with no active contact. Preserve
                # those values and list the positive-only statistic separately.
                valid = [r for r in frames if float(r[k])>0.]
                pos = min(valid,key=lambda r:float(r[k]),default={})
                stats.update({body+"_zeros":sum(float(r[k])==0 for r in frames),
                              "positive_"+k:pos.get(k),"positive_"+body+"_link":pos.get(body+"_body")})
        gaps.append(stats)
    write(OUT/"clearances.csv",gaps)


def original(base, suffix):
    folder = base/("build"+suffix)
    if folder.exists():
        return source(folder)
    m,cells = source(base/("source"+suffix))
    # Archive-only reruns must match the hashes of the actual submission.
    receipt = json.loads((OUT/"run.json").read_text())
    signed = receipt["failed"] if suffix else receipt
    assert digest(json.dumps(cells).encode())==signed["source"]
    return m,cells


def prior(base):
    old, v1 = original(base,"_v1")
    m,cells = source(base/"source_v1")
    _,v2 = source(base/"source")
    assert cells==v1 and old["id"]==m["id"] and m["is_private"] and not m["enable_gpu"]
    assert len(v1)==len(v2)
    changes = [(a,b) for a,b in zip(v1,v2) if a!=b]
    err = 'pl.waypoints("B", seed)'
    corrected = 'pl.waypoints("B", 0, seed)'
    assert len(changes)==1 and changes[0][0].replace(err,corrected)==changes[0][1]
    return dict(id=m["id"],version=1,status="ERROR",source=digest(json.dumps(cells).encode()),
                message="TypeError: Planner.waypoints() missing 1 required positional argument: 'seed'",
                location="phase10_routes_paths.refine",original=err,fix=corrected,
                included=False,retained="Kaggle v1")


def collect(base):
    m,cells = original(base,"")
    saved,remote = source(base/"source")
    assert m["id"]==saved["id"]=="geekdele/so101-phase10-routes" and cells==remote
    assert sorted(m["kernel_sources"])==sorted(saved["kernel_sources"])
    assert saved["is_private"] and not any(saved[k] for k in ("enable_tpu","enable_internet","enable_gpu"))
    listed = (base/"out/files.txt").read_text()
    assert all(name in listed for name in (*FILES,"full.zip"))
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    hashes = {}
    for name in FILES:
        data = (base/"out"/name).read_bytes()
        hashes[name] = digest(data)
        path = (FIG if name.endswith(".zip") else OUT)/name
        if path.exists():
            assert path.read_bytes()==data,name
        else:
            path.write_bytes(data)
    runtime = json.loads((OUT/"runtime.json").read_text())
    assert runtime["source"]=={n:digest((ROOT/"research"/n).read_bytes()) for n in runtime["source"]}
    trials = read(OUT/"trials.csv")
    receipt = dict(failed=prior(base),id=saved["id"],version=2,inputs=saved["kernel_sources"],gpu=False,
                   private=True,source=digest(json.dumps(cells).encode()),image=saved["docker_image"],
                   hashes=hashes,gate=audit(trials))
    verify_tracks(trials)
    summarize(trials)
    jaw_audit()
    (OUT/"run.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt["gate"])


if __name__=="__main__":
    collect(Path(sys.argv[1]))
