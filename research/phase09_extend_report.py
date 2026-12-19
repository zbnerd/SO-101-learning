"""Recompute metadata, matched denominators and cost estimates from exported metrics only."""
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

import matplotlib.pyplot as plt
import numpy as np

from phase09_domain_report import write
from phase09_extend_receipt import OUT, ROOT, receipt, source
from phase09_extend_spec import cases, admission, GROUPS
from phase09_extend_verify import verify_gpu, screen
from phase09_adapt_grid_report import interval, pairs, summary
from phase09_range_archive import read

FIG = ROOT/"figures/phase09/extend"
GPU = OUT/"gpu_notebook.json"


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def projected():
    source = OUT.parent/"phase09-compare-v1"
    records = [r for key in "ab" for r in read(source/f"expert_train_{key}.csv") if r["accepted"]=="1"]
    assert len(records) == len({r["seed"] for r in records}) == 108
    result = []
    for n in (5,10,17,30,50,100,200,500,1000):
        byte_counts = [int(r["bytes"]) for r in records]
        frames = n * mean(int(r["frames"]) for r in records)
        wall = sum(mean(float(r[k]) for r in records) for k in ("capture_s","elapsed"))
        result.append(dict(n=n,reference_n=len(records),projected_frames=frames,
                           compressed_GiB=n*mean(byte_counts)/2**30,
                           max_observed_per_demo_GiB=n*max(byte_counts)/2**30,
                           rgb_uint8_GiB=frames*2*96*128*3/2**30,
                           rgb_float32_GiB=frames*2*96*128*3*4/2**30,
                           steps_per_pass=math.ceil(frames/128),
                           old_3worker_min_if_all_succeed=n*wall/3/60))
    write(OUT,"capacity.csv",result)


def overlap(rows):
    seeds = {int(r["seed"]) for r in rows}
    hashes = {r[k] for r in rows for k in ("scene","initial")}
    result = []
    for path in sorted(OUT.parent.glob("phase*/*.csv")):
        if path.parent == OUT:
            continue
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            columns = set(reader.fieldnames or [])
            if not ("seed" in columns and {"initial","scene","poses"} & columns):
                continue
            old = set()
            for r in reader:
                old.add(r["seed"])
                assert hashes.isdisjoint((r.get("initial"),r.get("scene"))),path
            assert not seeds.intersection(int(s) for s in old if s and s.isdigit()),path
            result.append(dict(ledger=str(path.relative_to(OUT.parent)),unique_seeds=len(old),
                               has_scene=int("scene" in columns),has_initial=int("initial" in columns),
                               matches=0))
    return result


def capture_files(base,job,version,filenames):
    if job=="data" and version==1 and (OUT/"data_receipt.json").is_file():
        # The first submission predates the parent-process version fix. Recheck the
        # archived sources, not a regenerated notebook with that fix applied.
        meta, cells = source(base/"datasrc")
        info = json.loads((OUT/"data_receipt.json").read_text())
        assert info["version"] == meta["id"]+"/1" and info["cells"] == len(cells)
        assert info["source_sha256"] == sha256(json.dumps(cells).encode()).hexdigest()
        assert info["inputs"] == sorted(meta["kernel_sources"])
        assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_tpu"] or meta["enable_internet"])
    else:
        info = receipt(base/job,base/(job+"src"),version,False)
    info["outputs"] = {}
    for name in filenames:
        f = base/(job+"out")/name
        if name=="extend_data.json" and not f.is_file() and job=="data" and version==1:
            # Original kernel passed both file hash loops but failed while formatting runtime.
            path = f.with_name("so101-phase09-extend-data-00.log")
            error = "ModuleNotFoundError: No module named 'mujoco'"
            events = json.loads(path.read_text())
            first = next(e for e in events if error in e["data"])
            source_lines = (base/"datasrc"/"so101-phase09-extend-data-00.ipynb").read_text()
            assert 'numpy=np.__version__,mujoco=__import__' in source_lines
            logs = "".join(e["data"] for e in events)
            assert 'phase09_extend_data.py' in logs and 'line 114, in main' in logs
            rows = read(OUT/"attempts.csv")
            listing = set((base/"datafiles.txt").read_text().split())
            assert all(r["track"]+".npz" in listing and (not r["file"] or r["file"] in listing)
                       for r in rows)
            info.update(status="ERROR",reason=error,log_sha256=sha256(path.read_bytes()).hexdigest(),
                        error_time_s=first["time"],missing="extend_data.json")
            save("data_recovered.json",dict(shard=0,origin="post-hoc from attempts.csv and CLI file list",
                 counts=Counter(r["category"] for r in rows),bytes=sum(int(r["bytes"] or 0) for r in rows),
                 files_on_remote=dict(audit=len(rows),demos=sum(bool(r.get("file")) for r in rows))))
            continue
        if not f.is_file() and name in {"extend_normal.csv","extend_recovery.csv","extend_plans.csv"}:
            continue
        data = f.read_bytes()
        # Both the demonstration generator and the new GPU validation job
        # export extend_events.csv. Keep the first experiment immutable.
        target = "dev_"+name if job=="dev" and name=="extend_events.csv" else name
        if (OUT/target).exists():
            assert (OUT/target).read_bytes()==data
        else:
            (OUT/target).write_bytes(data)
        info["outputs"][target] = sha256(data).hexdigest()
    save(job+"_receipt.json",info)


def dataset():
    rows = read(OUT/"attempts.csv")
    info = json.loads((OUT/("data_recovered.json" if (OUT/"data_recovered.json").exists()
                             else "extend_data.json")).read_text())
    assigned = set(cases(info["shard"]))
    assert {(r["group"],int(r["seed"])) for r in rows} == assigned
    assert len(assigned) == len(rows) == len({r["initial"] for r in rows}) == len({r["scene"] for r in rows})
    assert Counter(r["category"] for r in rows) == Counter(info["counts"])
    for r in rows:
        assert r["category"]==admission(r) and int(r["accepted"])==int(r["category"]=="normal")
        assert bool(r.get("file")) == (r["category"] in ("normal","recovery"))
        if r.get("file"):
            assert int(r["frames"])*20 == int(r["commands"]) == int(r["steps"])
            assert len(r["sha256"]) == 64 and int(r["bytes"])>0
    assert sum(int(r.get("bytes") or 0) for r in rows)==info["bytes"]
    for key in ("normal","recovery"):
        group = [r for r in rows if r["category"]==key]
        if group:
            assert {r["sha256"] for r in group} == {r["sha256"] for r in read(OUT/f"extend_{key}.csv")}
    # Verify later ledgers too, but keep the submitted historical comparison set fixed.
    overlap_rows = overlap(rows)
    prior = OUT/"data_overlap.csv"
    if prior.exists():
        current = {row["ledger"]:row for row in overlap_rows}
        for old in read(prior):
            assert all(str(current[old["ledger"]][k])==v for k,v in old.items())
    else:
        write(OUT,prior.name,overlap_rows)
    result = []
    for group in GROUPS:
        sample = [r for r in rows if r["group"]==group]
        assert Counter(r["shape"] for r in sample)=={"round_bin":6,"square_bin":6}
        counts = {k:sum(int(r[k] or 0) for r in sample) for k in
                  ("home_clear","selected","plan","bilateral","hold","complete","strict_complete")}
        outcomes = Counter(r["category"] for r in sample)
        counts.update({k:outcomes[k] for k in ("normal","recovery","quality_hold","failure","incident")})
        num = sum(bool(r["file"]) for r in sample)
        low,high = interval(num,len(sample))
        reasons = Counter(r["reason"] or r["category"] for r in sample if not r["file"])
        result.append(dict(group=group,n=len(sample),**counts,exported=num,low=low,high=high,
                           stops=json.dumps(reasons,sort_keys=True)))
    write(OUT,"data_summary.csv",result)
    old = read(OUT/"reference.csv")
    assert len(old)==100
    groups = {"9n":old, **{k:[r for r in rows if r["group"]==k and r["file"]] for k in GROUPS}}
    features = []
    for k,exported in groups.items():
        for field in ("roll_min_rad","roll_max_rad","roll_travel_rad","roll_near_034_rad",
                      "jaw_min_rad","closing_frames","command_travel_rad"):
            values = [float(r[field]) for r in exported]
            features.append(dict(group=k,n=len(values),metric=field,
                                 minimum=min(values,default=None),median=median(values) if values else None,
                                 maximum=max(values,default=None)))
    write(OUT,"data_features.csv",features)
    # Match count and bin geometry without treating a recovery as a normal success.
    matched = []
    for shape in ("round_bin","square_bin"):
        pool = {k:sorted([r for r in rows if r["shape"]==shape and r["category"]=="normal"
                          and (r["group"]=="narrow")==k],key=lambda r:int(r["seed"])) for k in (False,True)}
        for wide,narrow in zip(pool[False],pool[True]):
            matched.append(dict(shape=shape,narrow=narrow["seed"],diverse=wide["seed"],
                                group=wide["group"]))
    save("data_pairs.json",dict(match="normal only, same shape, ascending seed",pairs=matched))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for c,marker,name in (("failure","x","Stopped"),("incident","X","Incident"),
                          ("quality_hold","^","Quality hold"),("normal","o","Normal"),
                          ("recovery","D","Recovery")):
        subset = [r for r in rows if r["category"]==c]
        if subset:
            ax.scatter([float(r["cube_radius_mm"]) for r in subset],
                       [float(r["dest_radius_mm"]) for r in subset],label=f"{name} ({len(subset)})",
                       marker=marker,s=40,alpha=.8)
    ax.set(xlabel="Base to cube centre (mm)",ylabel="Base to bin centre (mm)",title="Every attempted training scene")
    ax.legend(fontsize=8,frameon=False)
    for i,k in enumerate(("selected","hold","complete","exported")):
        bx.bar(np.arange(4)+(i-1.5)*.20,[r[k] for r in result],width=.19,label=k.capitalize())
    bx.set(xticks=np.arange(4),xticklabels=GROUPS,ylabel="Count / 12",ylim=(0,15),
           title="From selection to strict admission")
    bx.legend(ncols=2,frameon=False,fontsize=8)
    for a in (ax,bx):
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",alpha=.18)
    fig.savefig(FIG/"experts.png",dpi=165)
    plt.close(fig)


def sampler():
    rows = read(OUT/"sampler_scores.csv")
    times = read(OUT/"sampler_latency.csv")
    info = json.loads((OUT/"sampler.json").read_text())
    assert info["weights"] == json.loads(GPU.read_text())["plan"]["reuse"]
    assert len(rows)==40 and len(times)==16
    keys = {(r["model"],r["sampler"],r["application"]) for r in rows}
    assert len(keys)==len(rows) and all(int(r["n"])==info["points"] for r in rows)
    assert len({int(r["tp"])+int(r["fn"]) for r in rows})==1
    result = []
    for method,app in dict.fromkeys((r["sampler"],r["application"]) for r in rows):
        for mode in ("scratch","full"):
            pair = [r for r in rows if r["sampler"]==method and r["application"]==app
                    and r["model"].startswith("diffusion_"+mode+"_")]
            assert {r["model"][-2:] for r in pair}=={"43","47"}
            latency = [float(r["median_ms"]) for r in times if r["sampler"]==method
                       and r["model"] in {p["model"] for p in pair}]
            assert len(latency)==2
            means = {k:mean(float(r[k]) for r in pair) for k in ("rmse_deg","jaw_deg","close_f1","false_close")}
            result.append(dict(sampler=method,application=app,initialization=mode,models=2,
                               mean_median_ms=mean(latency),**means))
    write(OUT,"sampler_average.csv",result)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax.axvline(1000/30,color="#70777d",linestyle=":",linewidth=1)
    ax.text(1000/30+.5,.165,"30 Hz",color="#565f6c",fontsize=8)
    for mode,color in (("scratch","#aa6238"),("full","#006c86")):
        group = [r for r in result if r["initialization"]==mode]
        first = [r for r in group if r["application"]=="first"]
        for r in first:
            x,y = r["mean_median_ms"],r["jaw_deg"]
            ax.scatter(x,y,color=color,s=34)
            left = r["sampler"] == "DDIM4"
            ax.annotate(r["sampler"],(x,y),xytext=(-3 if left else 3,4),textcoords="offset points",
                        ha="right" if left else "left",fontsize=8)
        for key,style in (("chunk","-"),("ensemble","--")):
            curve = [next(r for r in group if r["sampler"]=="DDIM8" and
                          r["application"]==("first" if j==1 else f"{key}{j}")) for j in (1,2,4,8)]
            bx.plot([1,2,4,8],[r["jaw_deg"] for r in curve],linestyle=style,color=color,marker="o",
                    label=f"{mode} · {key}")
    ax.set(xlabel="Single-observation latency (ms)",ylabel="Jaw RMSE (degrees)",
           title="Sampler trade-off · 17 demonstrations")
    ax.margins(x=.19,y=.18)
    bx.set(xticks=[1,2,4,8],xlabel="Frames",ylabel="Jaw RMSE (degrees)",title="DDIM8 · same target times")
    bx.legend(frameon=False,fontsize=8)
    for a in (ax,bx):
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",alpha=.18)
    fig.savefig(FIG/"sampler.png",dpi=165)
    plt.close(fig)


def gpu(base,version):
    info = receipt(base/"new",base/"gpusrc",version,True)
    folder = base/"gpuout"
    card, = folder.rglob("extend_gpu.json")
    doc = json.loads(card.read_text())
    assert doc==json.loads(card.with_name("extend_progress.json").read_text())
    lookup = verify_gpu(doc,json.loads(GPU.read_text())["plan"])
    files = set((base/"gpufiles.txt").read_text().split())
    curves,ranks,metrics = [],[],[]
    for name,r in lookup.items():
        if r["origin"]=="extend":
            assert r==json.loads(card.with_name(name+".json").read_text())
            assert f"extend/{name}.pt" in files
        metrics.append({k:v for k,v in r.items() if k not in ("curve","workers")})
        curves.extend(dict(name=name,**c) for c in r["curve"])
        ranks.extend(dict(name=name,**w) for w in r["workers"])
    for k,values in [("metrics",metrics),("curves",curves),("workers",ranks)]:
        write(OUT,"gpu_"+k+".csv",values)
    info.update(card=sha256(card.read_bytes()).hexdigest(),verified=len(metrics),
                elapsed_s=doc["elapsed_s"],torch=doc["torch"],cuda=doc["cuda"])
    save("gpu_run.json",info)
    stats = []
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for i,n in enumerate((17,50,100)):
        for mode,color in (("scratch","#a0552f"),("full","#036a80")):
            rows = [r for r in metrics if r["size"]==n and r["mode"]==mode]
            for r in rows:
                line = r["name"]
                c = [p for p in curves if p["name"]==line]
                axes[i].plot([p["step"] for p in c],[p["val_deg"] for p in c],color=color,
                             label=mode if r["seed"]==43 else None,alpha=.7)
            axes[i].set(title=f"{n} demos",xlabel="Updates",ylabel="Validation RMSE (degrees)")
            axes[i].spines[["right","top"]].set_visible(False)
        axes[i].legend(frameon=False)
        for k in ("rmse_deg","mae_deg","jaw_deg","close_f1","false_close","ms"):
            a,b = [{r["seed"]:r[k] for r in metrics if r["size"]==n and r["mode"]==m}
                   for m in ("scratch","full")]
            diff = [b[s]-a[s] for s in a]
            half = 4.30265273*stdev(diff)/math.sqrt(3)
            stats.append(dict(n=n,metric=k,scratch=mean(a.values()),transfer=mean(b.values()),
                              delta=mean(diff),sd=stdev(diff),ci_low=mean(diff)-half,ci_high=mean(diff)+half))
    write(OUT,"gpu_paired.csv",stats)
    fig.savefig(FIG/"gpu_learning.png",dpi=165)
    plt.close(fig)


def development():
    rows = read(OUT/"extend_trials.csv")
    frozen = json.loads((OUT/"extend_freeze.json").read_text())
    assert frozen["card"] == json.loads((OUT/"gpu_run.json").read_text())["card"]
    assert frozen["trials"] == sha256((OUT/"extend_trials.csv").read_bytes()).hexdigest()
    assert frozen["results"] == screen(rows)["results"]
    write(OUT,"dev_summary.csv",list(summary(rows)))
    write(OUT,"dev_pairs.csv",list(pairs(rows)))
    write(OUT,"dev_overlap.csv",overlap(rows))


if __name__ == "__main__":
    base = Path(sys.argv[1])
    job = sys.argv[2]
    version = int(sys.argv[3]) if len(sys.argv)>3 else 1
    FIG.mkdir(parents=True,exist_ok=True)
    if job=="capacity":
        projected()
    elif job=="gpu":
        gpu(base,version)
    else:
        outputs = dict(data=["attempts.csv","extend_data.json","extend_events.csv","extend_plans.csv",
                             "extend_normal.csv","extend_recovery.csv","reference.csv"],
                       sampler=["sampler.json","sampler_scores.csv","sampler_latency.csv"],
                       dev=["extend_trials.csv","extend_steps.csv","extend_events.csv","extend_freeze.json"])
        capture_files(base,job,version,outputs[job])
        {"data":dataset,"sampler":sampler,"dev":development}[job]()
