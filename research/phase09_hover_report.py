"""Re-score the archived telemetry at the four initial hover targets and plot results."""
import csv
import hashlib
from collections import Counter
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
FOLDER = RESULTS/"phase09-hover-v1"


def longest(mask):
    """Longest time on one target. Never join different objects' runs."""
    spans = []
    for column in mask.T:
        edges = np.diff(np.r_[0,column,0].astype(int))
        spans.append(int((np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)).max(initial=0)))
    return max(spans)


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def original():
    rows = []
    for kind in ("bc","diffusion","hybrid","act"):
        for seed in (11,23,37,53,71):
            folder = RESULTS/"phase09_telemetry"/kind/f"seed_{seed}"
            info = json.loads((folder/"run.json").read_text())
            assert (info["model"],info["seed"],info["fps"])==(kind,seed,30)
            poses = read(folder/"gripper.csv")
            with (folder/"objects.csv").open() as src:
                reader = csv.DictReader(src)
                objects = [next(reader) for _ in range(4)]
            assert all(int(o["frame"])==0 and o["object"]==item for o,item in zip(objects,info["items"]))
            assert [int(p["frame"]) for p in poses]==list(range(1441))
            goals = np.array([[float(o[a+"_m"]) for a in "xyz"] for o in objects])+[0.,0.,.05]
            tcp = np.array([[float(p["tcp_"+a+"_m"]) for a in "xyz"] for p in poses])
            dist = tcp[:,None,:]-goals[None,:,:]
            xy = np.linalg.norm(dist[:,:,:2],axis=2)
            dz = abs(dist[:,:,2])
            strict = (xy<=.02)&(dz<=.015)
            loose = (xy<=.03)&(dz<=.02)
            rows.append(dict(model=kind,seed=seed,strict_any_frames=longest(strict),
                             strict_cube_frames=longest(strict[:,1:2]),loose_any_frames=longest(loose),
                             loose_cube_frames=longest(loose[:,1:2])))
    with (FOLDER/"original.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(folder):
    data = read(folder/"cases.csv")
    motion = read(folder/"motion.csv")
    by_seed = {row["seed"]:[] for row in data}
    assert len(by_seed)==len(data)
    for entry in motion:
        by_seed[entry["seed"]].append(entry)
    for row in data:
        trial = by_seed[row["seed"]]
        assert (row["commanded"]=="True")==bool(trial)
        if not trial:
            assert row["success"]=="False"
            continue
        assert row["case"]=="single" and [int(x["frame"]) for x in trial]==list(range(1,91))
        xyz = np.array([[float(x[j]) for j in "xyz"] for x in trial])
        error = (xyz-[float(row["true_x"]),float(row["true_y"]),.0645])*1000
        xy = np.linalg.norm(error[:,:2],axis=1)
        np.testing.assert_allclose(xy,[float(x["xy_mm"]) for x in trial],atol=1e-8)
        np.testing.assert_allclose(error[:,2],[float(x["dz_mm"]) for x in trial],atol=1e-8)
        tail = error[-15:]
        speed = np.linalg.norm(np.diff(xyz[-16:],axis=0),axis=1)*1000
        passed = (xy[-15:].max()<=20 and abs(tail[:,2]).max()<=15 and speed.max()<=1
                  and all(float(x["gap_mm"])>=30 and float(x["shift_mm"])<=2
                          and int(x["touched"])==0 for x in trial))
        assert bool(passed)==(row["success"]=="True")
    summary = {"sha256":{f:hashlib.sha256((folder/f).read_bytes()).hexdigest()
                         for f in ("motion.csv","cases.csv","hover.json")}}
    for group in sorted({r.get("split","diagnostic") for r in data}):
        part = [x for x in data if x.get("split","diagnostic")==group]
        subset = [x for x in part if x["case"]=="single"]
        traces = [item for r in subset for item in by_seed[r["seed"]]]
        stats = dict(cases=len(part),positive=len(subset),passed=sum(r["success"]=="True" for r in subset),
                     frames=len(traces),false_approach=sum(r["case"]!="single" and r["commanded"]=="True" for r in part),
                     decision={k:dict(Counter(x["decision"] for x in part if x["case"]==k))
                               for k in sorted({x["case"] for x in part})})
        for col in ("err_mm","ground_mm","center_mm","final_xy_mm","final_dz_mm"):
            vals = [abs(float(x[col])) for x in subset if x.get(col)]
            stats[col] = {"n":len(vals),"mean_abs":float(np.mean(vals)),"max_abs":max(vals)}
        for col in ("xy_mm","dz_mm","step_mm"):
            stats["last15_max_abs_"+col] = max(abs(float(x[col])) for x in traces if int(x["frame"])>75)
        stats["min_gap_mm"] = min(float(x["gap_mm"]) for x in traces)
        stats["api_under_1mm"] = sum(float(x.get("api_gap_mm",x["gap_mm"]))<1 for x in traces)
        summary[group] = stats
    (folder/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def plot():
    folder = RESULTS/"phase09-hover-v2"
    rows = [r for r in read(folder/"cases.csv") if r["case"]=="single" and r["split"]=="new"]
    track = read(folder/"motion.csv")
    fig,axes = plt.subplots(1,3,figsize=(13.4,4.0),layout="constrained")
    good,bad = "#087467","#bd4c23"
    for r in rows:
        x,y = float(r["true_x"])*1000,float(r["true_y"])*1000
        ok = r["success"]=="True"
        samples = [a for a in track if a["seed"]==r["seed"]]
        col = good if ok else bad
        axes[0].scatter(y,x,color=col,s=28,marker="o" if ok else "x")
        if samples:
            t = [float(s["sim_s"]) for s in samples]
            for ax,key in zip(axes[1:],("xy_mm","dz_mm")):
                ax.plot(t,[float(a[key]) for a in samples],color=col,alpha=.43,lw=1)
    axes[0].set(title="Cube layouts  /  teal = success",xlabel="World y (mm)",ylabel="World x (mm)")
    axes[0].invert_xaxis()
    axes[1].set(title="Horizontal miss (mm)",xlabel="Time (s)")
    axes[2].set(title="Height above target (mm)",xlabel="Time (s)")
    for ax,bottom,upper in zip(axes[1:],(0,-15),(20,15)):
        ax.axhspan(bottom,upper,color="#bedcc2",alpha=.4)
        ax.axvspan(2.5,3,color="#e6b353",alpha=.18)
        ax.set_xlim(0,3)
    fig.suptitle("Orange cube hover    /    30 unseen layouts    /    Final 0.5 s shaded in gold")
    fig.savefig(ROOT/"figures/phase09/hover.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    original()
    summarize(FOLDER)
    summarize(RESULTS/"phase09-hover-v2")
    plot()
