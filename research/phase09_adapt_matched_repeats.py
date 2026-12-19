"""Three training seeds on six shared development scenes. Count each recipe once."""
import json
import math
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_archive import OUT,FIG,read
from phase09_adapt_matched_archive import load
from phase09_adapt_matched_gate import DEVELOPMENT,RISK,PAIR
from phase09_adapt_report import write,wilson


BASE = {
    "scratch_5":(1,"trials.csv","diffusion_scratch"),
    "full_5":(2,"factor_trials.csv","diffusion_full"),
    "mix_5":(1,"trials.csv","diffusion_mix"),
    "scratch_17":(3,"matched_dev.csv","scratch_17"),
    "full_17":(3,"matched_dev.csv","full_17")
}
SEEDS = (43,47,53)
FIELDS = ("bilateral","hold","complete","strict_complete")
STEPS = {1:"steps.csv",2:"factor_steps.csv",3:"matched_dev_steps.csv",5:"matched_seeds_dev_steps.csv"}


def collect():
    rows = []
    for name,(v,f,k) in BASE.items():
        for r in read(OUT/f):
            if r["policy"]==k:
                rows.append(dict(r,version=v,recipe=name,training_seed=43))
    for t in load("seeds").values():
        r = t["meta"]
        name,s = r["policy"].rsplit("_",1)
        rows.append(dict(r,version=5,recipe=name,training_seed=int(s)))
    assert len(rows)==90
    assert {(r["recipe"],r["training_seed"],int(r["seed"])) for r in rows}=={
        (name,s,k) for name in BASE for s in SEEDS for k in DEVELOPMENT}
    # Include v1 and v2 too. Different random seeds may change commands only after handoff.
    for layout in DEVELOPMENT:
        cases = [r for r in rows if int(r["seed"])==layout]
        for key in PAIR:
            assert len({r[key] for r in cases})==1, (layout,key)
    return rows


def measurements():
    scores = {(r["mode"]+"_5",43):r for r in read(OUT/"pilot.csv")
              if r["kind"]=="diffusion" and r["mode"] in ("scratch","mix")}
    # v1 full was evaluated offline. Only the retraining in v2 actually controlled the jaw.
    scores["full_5",43], = [r for r in json.loads((OUT/"factor.json").read_text())
                            if r["mode"]=="full"]
    scores.update({(r["label"],43):r for r in read(OUT/"matched_scores.csv")
                   if r["size"]=="17"})
    scores.update({(r["label"].rsplit("_",1)[0],int(r["seed"])):r
                   for r in read(OUT/"matched_seeds_scores.csv")})
    assert len(scores)==len(BASE)*len(SEEDS)
    return scores


def commands(rows):
    groups = {}
    for version,file in STEPS.items():
        for r in read(OUT/file):
            if int(r["applied"]):
                groups.setdefault((version,r["track"]),[]).append(r)
    results = []
    for r in rows:
        actions = groups.get((r["version"],r["track"]),[])
        assert len(actions)==int(r["learned"])
        assert all(a["stage"]=="close" and a["decision"]=="clear" for a in actions)
        final = actions[-1] if actions else {}
        # A single frame above 9i TOUCH is not equivalent to the three-frame grasp gate.
        both = next((a["step"] for a in actions if min(float(a["left"]),float(a["right"]))>=.15),None)
        results.append(dict(model=r["recipe"],seed=r["training_seed"],scene_seed=r["seed"],
                commands=len(actions),final_rad=final.get("jaw_cmd"),reference_rad=final.get("reference_cmd"),
                final_gap_mm=final.get("gap_mm"),first_forces_step=both,
                gate=r["gate"],hold=r["hold"],complete=r["complete"],reason=r["reason"]))
    write(OUT,"matched_seed_jaw.csv",results)
    return results


def summarize(rows):
    by_seed = []
    scores = measurements()
    actual = commands(rows)
    for name in BASE:
        for s in SEEDS:
            sample = [r for r in rows if (r["recipe"],r["training_seed"])==(name,s)]
            jaw = [r for r in actual if r["model"]==name and r["seed"]==s and r["commands"]==50]
            count = {f:sum(int(r[f]) for r in sample) for f in FIELDS}
            risk = sum(any(int(r[k] or 0) for k in RISK) for r in sample)
            model = scores[name,s]
            failure = Counter(r["reason"] for r in sample if not int(r["complete"]))
            lo,hi = wilson(count["complete"],len(sample))
            by_seed.append(dict(model=name,seed=s,version=sample[0]["version"],
                episodes=len(sample),risk=risk,**count,**{f+"_rate":v/len(sample) for f,v in count.items()},
                complete_ci_low=lo,complete_ci_high=hi,
                applied=sum(int(r["learned"]) for r in sample),
                model_sha256=model["sha256"],fit_s=model.get("fit_s"),
                val_joint_rmse_deg=model["rmse_deg"],val_jaw_rmse_deg=model["jaw_deg"],
                jaw50=len(jaw),median_gap_mm=np.median([float(r["final_gap_mm"]) for r in jaw]) if jaw else None,
                wall_s=sum(float(r["elapsed"]) for r in sample),
                reasons="|".join(f"{k} {v}" for k,v in sorted(failure.items()))))
    write(OUT,"matched_by_seed.csv",by_seed)
    lookup = {(r["model"],r["seed"]):r for r in by_seed}
    summary = []
    contrasts = [("scratch_5","full_5"),("scratch_17","full_17"),
                 ("full_5","mix_5"),("full_5","full_17")]
    for field in FIELDS:
        for base,k in [("",n) for n in BASE]+contrasts:
            vals = np.array([(lookup[k,s][field]-(lookup[base,s][field] if base else 0))/6 for s in SEEDS])
            margin = 4.30265273*vals.std(ddof=1)/math.sqrt(3)
            summary.append(dict(field=field,baseline=base,model=k,mean=vals.mean(),sd=vals.std(ddof=1),
                     ci_low=vals.mean()-margin,ci_high=vals.mean()+margin,
                     improved=int((vals>0).sum()) if base else None))
    write(OUT,"matched_seed_estimates.csv",summary)
    return by_seed


def plot(by_seed):
    fig,axes = plt.subplots(2,2,figsize=(11.5,7.8),layout="constrained")
    for axis,step,label in zip(axes[0],("hold","complete"),("Lift and hold","Placement and HOME")):
        for j,s in enumerate(SEEDS):
            v = [r[step] for r in by_seed if r["seed"]==s]
            x = np.arange(len(v))+(j-1)*.25
            rect = axis.bar(x,v,width=.245,color=("#316698","#cf742c","#177d6b")[j],label=f"Seed {s}")
            axis.bar_label(rect,fontsize=8,padding=2)
        axis.set_xticks(range(len(BASE)),list(BASE),rotation=18,ha="right")
        axis.set(ylabel="Development episodes / 6",ylim=(0,7.7),title=label)
        axis.legend(ncol=3,fontsize=8,loc="upper center")
    for ax,field,label in zip(axes[1],("val_jaw_rmse_deg","median_gap_mm"),
                    ("Validation jaw RMSE (deg)","Median pad gap at command 50 (mm)")):
        for mode,marker in zip(BASE,("o","D","^","s","X")):
            r = [x for x in by_seed if x["model"]==mode and x[field] is not None]
            ax.scatter([float(x[field]) for x in r],[x["hold"] for x in r],
                       marker=marker,s=53,alpha=.77,label=mode)
        ax.set(xlabel=label,ylabel="Lift and hold / 6",ylim=(-.5,6.7))
    axes[1,1].axvline(28,color=".32",linestyle=":",label="28 mm cube",zorder=0)
    axes[1,0].legend(ncol=1,loc="center right",fontsize=8)
    fig.suptitle("Diffusion jaw handoff · same six scenes for each training seed")
    fig.savefig(FIG/"matched_seeds.png",dpi=145)
    plt.close(fig)


def losses():
    curves = {1:read(OUT/"curve.csv"),2:read(OUT/"factor_curve.csv"),
              3:read(OUT/"matched_curves.csv"),5:read(OUT/"matched_seeds_curves.csv")}
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained",sharey=True)
    out = []
    for name,(version,_,_) in BASE.items():
        mode,size = name.split("_")
        x = []
        for seed in SEEDS:
            if seed==43:
                r = [e for e in curves[version] if e["mode"]==mode and e["kind"]=="diffusion"
                     and e.get("size","5")==size]
            else:
                r = [e for e in curves[5] if e["label"]==name+"_"+str(seed)]
            assert [int(e["step"]) for e in r]==list(range(1,49))
            x.append([float(e["synthetic"]) for e in r])
        # Compare the same noise-prediction term across training modes.
        # Keep batches from different seeds separate before averaging over four updates.
        binned = np.array(x).reshape(3,12,4).mean(axis=2)
        xs = np.arange(4,49,4)
        y = binned.mean(axis=0)
        sd = binned.std(axis=0,ddof=1)
        for stop,mean,s in zip(xs,y,sd):
            out.append(dict(model=name,last_update=stop,mean=mean,sd=s))
        ax = axes[int(size=="17")]
        color = {"scratch":"#316698","full":"#cf742c","mix":"#177d6b"}[mode]
        ax.plot(xs,y,color=color,linewidth=2,label=mode)
        ax.fill_between(xs,binned.min(axis=0),binned.max(axis=0),alpha=.16,color=color)
        ax.set(title=size+" synthetic demonstrations",xlabel="Update",yscale="log")
    for ax in axes:
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Synthetic noise prediction MSE")
    fig.suptitle("Four-update windows · three training seeds · mean and range")
    fig.savefig(FIG/"matched_training.png",dpi=145)
    plt.close(fig)
    write(OUT,"matched_training_windows.csv",out)


if __name__=="__main__":
    plot(summarize(collect()))
    losses()
