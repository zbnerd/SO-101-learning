"""Summaries of saved 10i development trials. No standalone test split or refitting here."""
from collections import Counter
import json
from statistics import mean,median

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_grid_report import interval,pairs
from phase09_domain_report import write
from phase10_jaw_archive import FIG, OUT, load, read
from phase10_jaw_spec import BOUND, DECISIONS, METHODS

NAMES = ("FSM","Scratch","Transfer","Transfer + PPO","Transfer + SAC","Scratch + PPO","Scratch + SAC")
COLORS = ("#36465a","#cf7b34","#395ea9","#16796f","#773e91","#409b9f","#a66394")
SUBJECTS = dict(zip(METHODS,NAMES))
COL = dict(zip(METHODS,COLORS))


def totals(records):
    for policy in METHODS:
        sub = [r for r in records if r["policy"]==policy]
        if not sub:
            continue
        counts = {key:sum(int(r[key] or 0) for r in sub) for key in
                  ("selected","plan","descended","decisions","qualified","gate","bilateral","lift","hold",
                   "transfer","opened","withdraw","verified","physical","home","first","complete",
                   "strict_complete","collision","wrong","unexpected","recontacts","drop","fallback","overload")}
        done = counts["complete"]
        n = len(sub)
        low,high = interval(done,n)
        reached = [r for r in sub if int(r["issued"])]
        frames = [v for r in sub for v in r["commands"] if int(v["applied"])]
        def median_field(rows,name):
            return median(float(r[name]) for r in rows) if rows else None
        yield dict(policy=policy,n=n,**counts,rate=done/n,low=low,high=high,
                   closure=len(reached),after_closure=done/len(reached) if reached else None,
                   mean_score=mean(float(r["score"]) for r in sub),
                   median_peak_N=median_field(reached,"peak_pad_n"),
                   median_sim_s=median_field(sub,"duration"),median_wall_s=median_field(sub,"elapsed"),
                   median_diffusion_ms=median_field(frames,"diffusion_ms"),
                   median_correction_ms=median_field(frames,"residual_ms"),
                   jaw_commands=len(frames),
                   max_abs_delta_rad=max([abs(float(f["jaw_delta"])) for f in frames],default=None),
                   reasons=json.dumps(Counter(r["reason"] for r in sub if not int(r["complete"])),sort_keys=True))


def extra_costs(row):
    """Each term is a counterfactual debit on a fixed successful trajectory. No retroactive grading."""
    frames = [v for v in row["commands"] if int(v["applied"])]
    if not frames:
        return {}
    def values(k):
        return np.array([float(v[k]) for v in frames])
    end = frames[-1]
    x = values("xy_mm")
    pads = np.array([values("left"),values("right")])[:,-3:]
    delta = values("jaw_delta")/BOUND
    # Bounded deficits. Increasing pressure cannot compensate for a dropped object.
    return dict(alignment=.5*(1.-np.clip((x[0]-x[-1])/5.,-1.,1.)),
                imbalance=min(np.abs(pads[0]-pads[1]).mean()/12.,1.),
                bilateral=1.-np.all(pads>=.15,axis=0).mean(),slip=min(float(row["grip_drift_mm"] or 0)/2.,1.),
                push=min(float(row["prelift_push_mm"] or 0)/2.,1.),force=min(float(row["peak_pad_n"])/12.,1.),
                energy=np.mean(delta**2),rate=float(np.mean(abs(np.diff(delta)))/2) if len(delta)>1 else 0.,
                jerk=min(np.max(values("jaw_jerk"))/1300.,1.),gap_mm=float(end["gap_mm"]))


def sensitivity(rows):
    for r in rows:
        values = extra_costs(r)
        if not values:
            continue
        score = float(r["score"])
        done = int(r["complete"])
        gap_mm = values.pop("gap_mm")
        for k,v in values.items():
            assert 0<=v<=1
            # The 10d baseline already deducts energy. Remove it before a one-at-a-time contrast.
            ref = score+done*float(r["residual_cost"])
            yield dict(policy=r["policy"],seed=r["seed"],complete=done,gap_mm=gap_mm,
                       component=k,normalized=v,reference=ref,with_one_cost=ref-done*v,
                       applied_cost=done*v)


def ablate(rows):
    """Unchanged trajectory, outcome and first completion. Vary a single debit from a common reference."""
    samples = list(sensitivity(rows))
    write(OUT,"sensitivity.csv",samples)
    short = dict(alignment="Alignment",imbalance="Force gap",bilateral="Pad loss",slip="Slip",
                 push="Push",force="Peak force",energy="Energy",rate="Variation",jerk="Jerk")
    methods = [m for m in METHODS if any(r["policy"]==m and r["commands"] for r in rows)]
    scores = []
    for name in methods:
        subset = [r for r in rows if r["policy"]==name]
        reference = mean(float(r["score"])+int(r["complete"])*float(r.get("residual_cost") or 0)
                         for r in subset)
        for key in short:
            group = [r for r in samples if r["policy"]==name and r["component"]==key]
            costs = [r["applied_cost"] for r in group if r["complete"]]
            assert len(costs)==sum(int(r["complete"]) for r in subset)
            assert all(r["applied_cost"]==0 for r in group if not r["complete"])
            for weight in (.25,.5,1.,2.):
                change = weight*sum(costs)/len(subset)
                scores.append(dict(policy=name,component=key,n=len(subset),complete=len(costs),
                              weight=weight,mean_score_base=reference,mean_charge=change,
                              mean_score_debit=reference-change,
                              mean_charge_given_complete=weight*mean(costs) if costs else None))
    write(OUT,"ablation.csv",scores)
    mat = np.array([[r["mean_charge_given_complete"] for r in scores if
                     r["weight"]==1 and r["policy"]==name] for name in methods],dtype=float)
    fig,ax = plt.subplots(figsize=(11,3.5),layout="constrained")
    ax.imshow(mat,aspect="auto",cmap="YlGnBu",vmin=0,vmax=1)
    for (i,j),x in np.ndenumerate(mat):
        ax.text(j,i,f"{x:.3f}" if np.isfinite(x) else "n/a",ha="center",va="center",
                color="white" if x>.55 else "#12344a")
    names = [f"{SUBJECTS[m]} (n={sum(int(r['complete']) for r in rows if r['policy']==m)})"
             for m in methods]
    ax.set(yticks=np.arange(len(methods)),yticklabels=names,xticks=np.arange(len(short)),
           xticklabels=list(short.values()),title="One cost at a time   |   Mean debit per completed trial, unit weight")
    ax.set_xlabel("Retrospective scoring on fixed validation trajectories   ·   No policy update")
    fig.savefig(FIG/"costs.png",dpi=160)
    plt.close(fig)


def closed_loop(data):
    """Equal first 18 jaw commands, measured policy response after the first perturbation."""
    for trial in data.values():
        row = trial["meta"]
        if row["split"]!="validation" or not row["algo"]:
            continue
        key = "jaw_scratch" if "scratch" in row["policy"] else "jaw_full"
        plain = data[f"narrow_{row['seed']}_{key}"]
        a,b = plain["actions"],trial["actions"]
        assert len(a[:18])==len(b[:18])
        for i,(first,second) in enumerate(zip(a[:19],b[:19],strict=True)):
            assert all(first[k]==second[k] for k in ("rgb","frame","jaw_base"))
            if i<18:
                assert first["jaw_cmd"]==second["jaw_cmd"]
        n = min(sum(int(x["applied"]) for x in seq) for seq in (a,b))
        x = dict(seed=row["seed"],policy=row["policy"],base=key,matched_frames=n,
                 base_reason=plain["meta"]["reason"],reason=row["reason"])
        for name in ("complete","strict_complete","hold","gate","peak_pad_n","prelift_push_mm","grip_drift_mm"):
            if row[name] and plain["meta"][name]:
                x[name+"_change"] = float(row[name])-float(plain["meta"][name])
        if n:
            def vals(seq,k):
                return np.array([float(r[k]) for r in seq[:n]])
            cmd = vals(b,"jaw_cmd")-vals(a,"jaw_cmd")
            direct = vals(b,"jaw_delta")
            feedback = vals(b,"jaw_base")-vals(a,"jaw_base")
            np.testing.assert_allclose(cmd,direct+feedback,atol=1e-12)
            indices = vals(b,"frame").astype(int)+1
            encoder = trial["q"][indices,5]-plain["q"][indices,5]
            x.update(max_direct_mrad=1000*np.max(abs(direct)),max_feedback_mrad=1000*np.max(abs(feedback)),
                     max_cmd_mrad=1000*np.max(abs(cmd)),max_encoder_mrad=1000*np.max(abs(encoder)),
                     last_gap_change_mm=vals(b,"gap_mm")[-1]-vals(a,"gap_mm")[-1])
        yield x


def decisions(data):
    """The sensor indices are post-integration. Never use the current or next interval as an input."""
    for name,d in data.items():
        r = d["meta"]
        if not int(r["decisions"]) or r["split"]=="fault":
            continue
        frames = [int(s["frame"]) for s in d["actions"]]
        pads = d["sensor"][frames,:2]
        first = np.flatnonzero(np.max(pads,axis=1)>=.15)
        bilateral = np.flatnonzero(np.min(pads,axis=1)>=.15)
        for j in DECISIONS[:int(r["decisions"])]:
            i = frames[j]-1
            assert i==frames[j-1] and d["state"][i]=="GRASP"
            left,right = d["sensor"][i,:2]
            yield dict(track=name,split=r["split"],seed=r["seed"],policy=r["policy"],step=j,
                       prior_frame=i,left_n=left,right_n=right,touch=int(max(left,right)>=.15),
                       first_touch_after_step=first[0] if len(first) else None,
                       first_bilateral_after_step=bilateral[0] if len(bilateral) else None,
                       gate=r["gate"],hold=r["hold"])


def timing(data):
    """Post-hoc sensor audit only. A later decision would require new guarded trials."""
    rows,labels,table = [],[],[]
    for policy in METHODS:
        for name,d in sorted(data.items()):
            r = d["meta"]
            if r["policy"]!=policy or r["split"]!="validation" or not int(r["decisions"]):
                continue
            frames = [int(s["frame"]) for s in d["actions"]]
            assert len(frames)==50 and np.array_equal(np.diff(frames),np.ones(49))
            touches = np.sum(d["sensor"][frames,:2]>=.15,axis=1)
            table.append(touches)
            labels.append(SUBJECTS[policy]+"    "+r["seed"])
            for j in range(18,50):
                before = touches[:j]
                rows.append(dict(track=name,seed=r["seed"],policy=policy,step=j,remaining=50-j,
                                 live=int(j in DECISIONS),prior_pads=before[-1],
                                 any_seen=int(np.any(before)),both_seen=int(np.any(before==2)),
                                 last_3_both=int(np.all(before[-3:]==2))))
    write(OUT,"timing.csv",rows)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#e4eaf2","#e89445","#117d76"]
    fig,ax = plt.subplots(figsize=(11.6,7),layout="constrained")
    ax.imshow(table,cmap=ListedColormap(colors),vmin=0,vmax=2,aspect="auto",interpolation="nearest")
    for j in DECISIONS:
        ax.axvline(j-.5,color="#243857",ls="--",lw=1.8)
    for j in (5.5,11.5,17.5):
        ax.axhline(j,color="white",lw=3)
    ax.set(yticks=range(len(table)),yticklabels=labels,xticks=[0,5,10,15,18,20,25,30,34,40,45,49],
           xlabel="Closure command index (0–49)    /    pad force measured at the end of each interval")
    ax.tick_params(axis="y",labelsize=9)
    ax.set_title("Both decisions used below-threshold readings on all 24 validation trials",loc="left",pad=36)
    handles = [Patch(facecolor=c,label=l) for c,l in zip(colors,("Neither pad","One pad","Both pads"))]
    handles += [plt.Line2D([],[],color="#243857",ls="--",label="Decision before command 18 or 34")]
    ax.legend(handles=handles,ncol=4,loc="lower left",bbox_to_anchor=(0,1),frameon=False,fontsize=9)
    fig.savefig(FIG/"timing.png",dpi=155)
    plt.close(fig)


def training():
    rows,updates = read(OUT/"jaw_train.csv"),read(OUT/"jaw_updates.csv")
    fig,panels = plt.subplots(1,3,figsize=(11.6,3.25),layout="constrained")
    for algo in ("ppo","sac"):
        for field,ax,title in zip(("score","actor_loss","critic_loss"),panels,
                                  ("Partial return per attempt","Actor objective","Value / critic MSE")):
            subset = [r for r in (rows if field=="score" else updates) if r["algo"]==algo]
            if field=="critic_loss" and algo=="ppo":
                field="value_loss"
            grid = np.array([[mean(float(v[field]) for v in subset
                                    if int(v["replica"])==seed and int(v["batch"])==batch)
                             for batch in (0,1)] for seed in (43,47,53)])
            # Distinguish nearly identical returns from the two training algorithms.
            loc = np.array([1,2])+(-.018 if algo=="ppo" else .018)
            mu = grid.mean(0)
            color = COL["jaw_"+algo]
            ax.errorbar(loc,mu,yerr=grid.std(0,ddof=1),fmt="-o",color=color,capsize=4,label=algo.upper())
            ax.set(xticks=[1,2],xlabel="Update batch",title=title,xlim=(.7,2.3))
            ax.grid(axis="y",alpha=.22)
    # One pre-delegation refusal in batch 1 changes the attempted-episode mean.
    # Plot the conditional contrast separately to expose the actual training signal.
    conditional = [mean(float(r["score"]) for r in rows if int(r["batch"])==batch
                        and int(r["decisions"])) for batch in (0,1)]
    panels[0].plot([1,2],conditional,"--",color="#aa6332",label="With decisions (pooled)")
    panels[0].legend(fontsize=8)
    fig.suptitle("10i   |   Development only   ·   3 initialization seeds, mean ± SD",fontsize=13)
    fig.savefig(FIG/"training.png",dpi=160)
    plt.close(fig)


def development(rows,results):
    fig,(axis,stages) = plt.subplots(1,2,figsize=(11.6,4),layout="constrained")
    names = [SUBJECTS[r["policy"]] for r in results]
    for j,r in enumerate(results):
        c = COL[r["policy"]]
        axis.hlines(j,r["low"],r["high"],color=c,linewidth=2)
        axis.scatter(r["rate"],j,color=c,s=46)
        axis.text(1.04,j,f"{r['complete']}/{r['n']}",va="center")
    axis.set(yticks=range(len(names)),yticklabels=names,xlim=(-.04,1.22),ylim=(len(names)-.5,-.5),
             xlabel="Completion probability",title="Placement + HOME   ·   95% Wilson intervals")
    axis.grid(axis="x",alpha=.2)
    axis.spines[["top","right","left"]].set_visible(False)
    matrix = np.array([[r[k] for k in ("closure","gate","hold","transfer","verified","complete","strict_complete")]
                       for r in results])
    stages.imshow(matrix,aspect="auto",vmin=0,vmax=results[0]["n"],cmap="Blues")
    for (i,j),val in np.ndenumerate(matrix):
        stages.text(j,i,str(val),color="white" if val>3 else "#17304c",ha="center",va="center")
    stages.set(xticks=range(7),xticklabels=("Jaw","Gate","Hold","Carry","Verify","Done","Strict"),yticks=[],
               title="Stage counts among six development scenes")
    fig.savefig(FIG/"validation.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(11.6,5.5),layout="constrained",sharex=True)
    for col,prefix in enumerate(("jaw_full","jaw_scratch")):
        for key in (prefix,"jaw_ppo" if col==0 else "jaw_scratch_ppo","jaw_sac" if col==0 else "jaw_scratch_sac"):
            seq = [r["commands"] for r in rows if r["policy"]==key and len(r["commands"])==50
                   and all(int(f["applied"]) for f in r["commands"])]
            if not seq:
                continue
            for i,ax in enumerate(axes[:,col]):
                block = np.array([[float(f["jaw_delta"])*1000 if i==0 else min(float(f["left"]),float(f["right"]))
                                   for f in stream] for stream in seq])
                t = np.arange(1,51)/30
                ax.plot(t,np.median(block,0),lw=2,color=COL[key],label=f"{SUBJECTS[key]} (n={len(block)})")
                ax.fill_between(t,*np.percentile(block,[25,75],axis=0),alpha=.12,color=COL[key])
                ax.grid(axis="y",alpha=.22)
        axes[0,col].set(title=SUBJECTS[prefix]+"   /   median and IQR")
        axes[0,col].legend(loc="best",fontsize=8)
        axes[1,col].set(xlabel="Time since closure started (s)")
        axes[1,col].axhline(.15,color="0.4",lw=.85,ls="--")
    axes[0,0].set_ylabel("Applied correction (mrad)")
    axes[1,0].set_ylabel("Lower pad force (N)")
    fig.savefig(FIG/"pulses.png",dpi=160)
    plt.close(fig)


def main():
    data = load()
    rows = [dict(d["meta"],commands=d["actions"]) for d in data.values() if d["meta"]["split"]=="validation"]
    results = list(totals(rows))
    write(OUT,"summary.csv",results)
    write(OUT,"pairs.csv",list(pairs(rows)))
    ablate(rows)
    write(OUT,"response.csv",list(closed_loop(data)))
    write(OUT,"decisions.csv",list(decisions(data)))
    timing(data)
    training()
    development(rows,results)
    print(json.loads((OUT/"jaw_gate.json").read_text())["ranks"])


if __name__=="__main__":
    main()
