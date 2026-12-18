"""Summarize retrieved measurements only. No optimization or simulation runs."""
import math

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_archive import load, OUT, FIG, read
from phase09_domain_report import write
from phase09_adapt_design import SIZES, SEEDS
from phase09_adapt_selection import WINNER, TRANSFER

KINDS = ("bc","act","diffusion")
MODES = ("zero","scratch","full","head","vision","mix","state","sim100")
C = ("#2568ae","#e48234","#208767")
LABEL = ("BC","ACT","Diffusion")


def wilson(n,total):
    if not total:
        return "",""
    p,z = n/total,1.95996398454
    d = 1+z*z/total
    mid = (p+z*z/(2*total))/d
    h = z*math.sqrt((p*(1-p)+z*z/(4*total))/total)/d
    return max(0,mid-h),min(1,mid+h)


def rates(rows):
    out = []
    for key in dict.fromkeys(r["policy"] for r in rows):
        a = [r for r in rows if r["policy"]==key]
        def count(k):
            return sum(int(x[k] or 0)>0 for x in a)
        n = count("complete")
        stats = dict(policy=key,episodes=len(a),complete=n)
        stats.update({k:count(k) for k in
            ("detected","selected","ik","plan","down","delegated","learned","bilateral","gate",
             "lift","hold","transfer","physical","verified","home","strict_complete","wrong","collision",
             "unexpected","recontact","drop","fallback")})
        lo,hi = wilson(n,len(a))
        stats.update(ci_low=lo,ci_high=hi,applied=sum(int(r["learned"]) for r in a),
                     safe_stop=sum(r["stop"]=="SAFE_STOP" for r in a),
                     mean_sim_s=np.mean([float(r["duration"]) for r in a]),
                     mean_wall_s=np.mean([float(r["elapsed"]) for r in a]))
        out.append(stats)
    return out


def changes(rows,pairs):
    """A split is the comparison unit. Do not treat correlated model runs as iid."""
    by = {(r["policy"],r["seed"]):r for r in rows}
    assert len(by)==len(rows)
    result = []
    for ref,candidate in pairs:
        for field in ("bilateral","hold","complete","strict_complete"):
            table = np.zeros((2,2),int)
            for seed in sorted({r["seed"] for r in rows}):
                a = int(by[ref,seed][field])
                b = int(by[candidate,seed][field])
                table[a,b] += 1
            neither,gained,lost,both = map(int,table.ravel())
            off = gained+lost
            p = min(1,2*sum(math.comb(off,x) for x in range(1+min(gained,lost)))/2**off)
            result.append(dict(reference=ref,candidate=candidate,event=field,both=both,neither=neither,
                gained=gained,lost=lost,delta_pp=100*(gained-lost)/table.sum(),exact_p=p))
    return result


def pilot():
    tracks = load()
    rows = [d["meta"] for d in tracks.values()]
    steps = read(OUT/"steps.csv")
    commands = []
    for r in rows:
        if not int(r["learned"]):
            continue
        frames = [f for f in steps if f["track"]==r["track"]]
        assert [int(f["step"]) for f in frames]==list(range(50))
        jaw = np.array([float(f["jaw_cmd"]) for f in frames])
        ref = np.array([float(f["reference_cmd"]) for f in frames])
        commands.append(dict(track=r["track"],policy=r["policy"],seed=r["seed"],
                  min_rad=jaw.min(),min_step=jaw.argmin(),last_rad=jaw[-1],last_ref_rad=ref[-1],
                  reopened_rad=jaw[-1]-jaw.min(),travel_rad=np.abs(np.diff(jaw)).sum(),
                  delta_ref_rms_rad=np.mean((jaw-ref)**2)**.5))
    write(OUT,"jaw.csv",commands)
    summary = rates(rows)
    write(OUT,"rollup.csv",summary)
    write(OUT,"handoff_changes.csv",changes(rows,[("bc_scratch","bc_head"),
        ("act_scratch","act_head"),("diffusion_scratch","diffusion_mix"),("classical","diffusion_mix")]))
    scores = read(OUT/"pilot.csv")
    by_method = {(r["kind"],r["mode"]):r for r in scores}
    curve = read(OUT/"curve.csv")
    fig,axes = plt.subplots(2,3,figsize=(13,6.8),layout="constrained")
    colors = plt.cm.tab10(np.linspace(0,1,6))
    for i,k in enumerate(KINDS):
        a,b = axes[:,i]
        for j,mode in enumerate(MODES[1:-1]):
            values = [float(r["synthetic"]) for r in curve if r["kind"]==k and r["mode"]==mode]
            a.plot(range(1,len(values)+1),values,color=colors[j],lw=1,label=mode)
        a.set(yscale="log",title=LABEL[i],xlabel="Update",ylabel="Synthetic loss")
        if i==0:
            a.legend(fontsize=7,ncol=2)
        for j,field in enumerate(("close_f1","false_close")):
            values = [float(by_method[k,m][field]) for m in MODES]
            b.bar(np.arange(len(MODES))+.36*(j-.5),values,width=.36,color=C[j],
                  label=("Closing F1","False close rate")[j])
        b.set(ylim=(0,1.02),ylabel="Simulation validation")
        b.set_xticks(np.arange(len(MODES)),MODES,rotation=36,ha="right")
        if i==0:
            b.legend(fontsize=8)
    fig.savefig(FIG/"pilot.png",dpi=145)
    plt.close(fig)
    fig,axes = plt.subplots(3,4,figsize=(10,6.3),layout="constrained")
    for i,(family,label) in enumerate(zip(KINDS,LABEL,strict=True)):
        nominated = next(r["policy"].split("_")[1] for r in summary
                         if r["policy"].startswith(family+"_") and not r["policy"].endswith("_scratch"))
        for j,mode in enumerate(("zero","scratch",nominated,"sim100")):
            a = axes[i,j]
            r = by_method[family,mode]
            cm = np.array([[int(r["tn"]),int(r["fp"])],[int(r["fn"]),int(r["tp"])]])
            frac = cm/cm.sum(1,keepdims=True)
            a.imshow(frac,cmap="Blues",vmin=0,vmax=1)
            for (y,x),count in np.ndenumerate(cm):
                a.text(x,y,str(count),ha="center",va="center",color="white" if frac[y,x]>.6 else "#10284a")
            a.set_xticks((0,1),("Other","Close") if i==2 else ("",""))
            a.set_yticks((0,1),("Other","Close") if j==0 else ("",""))
            a.set_title(label+" · "+mode,fontsize=10)
    fig.supxlabel("Predicted event")
    fig.supylabel("Expert event")
    fig.suptitle("Closing decisions · counts and row-normalized shading")
    fig.savefig(FIG/"confusion.png",dpi=145)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
    x = np.arange(len(summary))
    for j,k in enumerate(("hold","complete","strict_complete")):
        axes[0].bar(x+(j-1)*.25,[r[k] for r in summary],width=.25,color=C[j],label=k)
    axes[0].set(ylabel="Episodes / 6",title="Paired jaw handoffs",ylim=(0,7.2))
    axes[0].legend(fontsize=8,ncol=3)
    axes[0].set_xticks(x,[r["policy"] for r in summary],rotation=33,ha="right")
    for j,r in enumerate(summary):
        d = tracks["narrow",3301000,r["policy"]]
        a = np.flatnonzero(d["state"]=="GRASP")
        if len(a):
            t = a-a[0]
            axes[1].plot(t/30,d["command"][a,5],lw=1.6,label=r["policy"])
    axes[1].set(xlabel="Time from grasp entry (s)",ylabel="Command (rad)",
                title="Applied jaw setpoints · 3301000")
    axes[1].legend(fontsize=7)
    fig.savefig(FIG/"handoff.png",dpi=145)
    plt.close(fig)


def efficiency():
    rows = read(OUT/"prefix.csv")
    fig,axes = plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    out,contrasts = [],[]
    for axis,field,title in zip(axes.flat,("rmse_deg","close_f1","false_close","tcp_mm"),
                                ("6-axis RMSE (deg)","Closing F1","False close rate","FK error (mm)")):
        for j,m in enumerate(("scratch",TRANSFER[WINNER])):
            arr = np.asarray([[float(next(r for r in rows if int(r["seed"])==seed and
                int(r["size"])==n and r["mode"]==m)[field]) for seed in SEEDS] for n in SIZES])
            avg,sd = arr.mean(1),arr.std(1,ddof=1)
            if not j:
                base = arr
            else:
                for n,pair in zip(SIZES,arr-base,strict=True):
                    delta = pair.mean()
                    margin = 4.30265273*pair.std(ddof=1)/math.sqrt(len(pair))
                    contrasts.append(dict(size=n,field=field,transfer_minus_scratch=delta,
                        ci_low=delta-margin,ci_high=delta+margin,
                        improved=int((pair>0 if field=="close_f1" else pair<0).sum())))
            for n,v,s in zip(SIZES,avg,sd):
                margin = 4.30265273*s/math.sqrt(3)
                out.append(dict(size=n,mode=m,field=field,mean=v,sd=s,ci_low=v-margin,
                                ci_high=v+margin))
            axis.errorbar(SIZES,avg,yerr=sd,color=C[j],marker="o",capsize=4,label=m)
        axis.set(xscale="log",ylabel=title,xlabel="Train demonstrations")
        axis.set_xticks(SIZES,list(map(str,SIZES)))
        axis.minorticks_off()
        axis.legend(fontsize=8)
    fig.suptitle("48 updates per run · mean and SD across 3 seeds")
    fig.savefig(FIG/"efficiency.png",dpi=145)
    plt.close(fig)
    write(OUT,"estimates.csv",out)
    write(OUT,"paired.csv",contrasts)


def factorial():
    raw = read(OUT/"factor_trials.csv")
    raw += [r for r in read(OUT/"trials.csv") if r["policy"].startswith("diffusion")]
    summaries = rates(raw)
    write(OUT,"factor_rollup.csv",summaries)
    write(OUT,"factor_changes.csv",changes(raw,[("diffusion_scratch","diffusion_full"),
        ("diffusion_random_mix","diffusion_mix"),("diffusion_scratch","diffusion_random_mix"),
        ("diffusion_full","diffusion_mix")]))
    trials = {**load(),**load("factor")}
    names = ("scratch","random_mix","full","mix")
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    a,b,c,d = axes.ravel()
    for j,k in enumerate(("bilateral","hold","complete")):
        y = [next(r[k] for r in summaries if r["policy"]=="diffusion_"+m) for m in names]
        a.bar(np.arange(4)+(j-1)*.25,y,width=.25,color=C[j],label=k)
    a.set_xticks(range(4),names)
    a.set(title="Diffusion · paired development episodes",ylabel="Episodes / 6",ylim=(0,7.3))
    for i,m in enumerate(names):
        if not next(r["bilateral"] for r in summaries if r["policy"]=="diffusion_"+m):
            a.text(i,.16,"0 / 6",ha="center",color="#46586b")
    a.legend(fontsize=8,ncol=3)
    for i,m in enumerate(names):
        jaw = []
        for seed in range(3301000,3301006):
            record = trials["narrow",seed,"diffusion_"+m]
            frames = np.where(record["state"][:-1]=="GRASP")[0]
            jaw.append(record["command"][frames,5])
        if any(len(series) for series in jaw):
            # Include every executed sample, without padding a stopped run as a held grasp.
            for j,series in enumerate(jaw):
                b.plot(np.arange(len(series))/30,series,color=C[i//2],
                       ls=("--","-")[i%2],alpha=.65,lw=1.45,label=m if not j else None)
    b.set(title="Jaw commands · all 6 episodes",xlabel="Time after grasp entry (s)",ylabel="Command (rad)")
    b.legend(fontsize=8)
    probe = read(OUT/"prefix_probe.csv")+read(OUT/"factor_probe.csv")
    policies = ("bc scratch","bc vision","diffusion full","diffusion random_mix")
    labels = ("BC scratch","BC vision","Diffusion full","Diffusion random mix")
    for i,change in enumerate(("normal","black","no_history")):
        rows = [next(r for r in probe if r["kind"]+" "+r["mode"]==name and r["change"]==change)
                for name in policies]
        if i:
            c.bar(np.arange(4)+.34*(i-1.5),[float(r["jaw_shift_deg"]) for r in rows],
                  width=.34,label=change,color=C[i])
        d.bar(np.arange(4)+.24*(i-1),[int(r["fp"])/(int(r["points"])-int(r["positive"])) for r in rows],
              width=.24,label=change,color=C[i])
    c.set(title="Input substitutions · jaw RMS shift",ylabel="Change from normal (deg)")
    d.set(title="Input substitutions · false close rate",ylim=(0,.69),ylabel="Fraction of non-closing frames")
    for axis in (c,d):
        axis.set_xticks(range(4),labels,rotation=16,ha="right")
        axis.legend(fontsize=8,ncol=3)
    fig.savefig(FIG/"factor.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    pilot()
    if (OUT/"prefix.csv").exists():
        efficiency()
        factorial()
