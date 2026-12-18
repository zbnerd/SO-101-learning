"""Analysis of saved CPU records. Paired endpoints and stage-specific denominators."""
from collections import Counter, defaultdict
import json
import numpy as np

from phase09_sight_archive import FIG, OUT, load, example, read, write
from phase09_range_report import CHECKS, GAUGES, rate, flag, failure, seen, split, measurements
from phase09_sight_protocol import METHODS, START

STAGES = ["home_clear","seen","detected","plan","bilateral","hold","plan_planned",
          "transfer","physical","verified","home","complete","strict_complete"]


def assess(rows):
    checks = dict(CHECKS,home_clear=None,seen=None,look_ok="look_attempt",
                  resolved="home_missed",false_bin="seen",transport_plan="PLAN_TRANSPORT",
                  false_start=None,rescued="home_missed",any_move="home_missed",
                  first_bin=None,active_bin="any_move",active_done="any_move",
                  grip_loss="TRANSPORT",pad_return="RETRACT",false_done="verified")
    recordings = defaultdict(list)
    for it in read(OUT/"readings.csv"):
        recordings[it["track"]].append(it)
    stats,pairs,failures,costs = [],[],[],[]
    for row in rows:
        row["category"] = failure(row)
        row["look_attempt"] = int(flag(row,"moves")>0)
        row["look_ok"] = int(row["look_attempt"] and row["moves"]==row["arrivals"])
        row["home_missed"] = 1-flag(row,"home_clear")
        row["resolved"] = row["home_missed"]*flag(row,"seen")
        row["rescued"] = row["home_missed"]*flag(row,"complete")
        row["transport_plan"] = int(seen(row,"TRANSPORT"))
        row["false_start"] = int(seen(row,"APPROACH") and not flag(row,"selected"))
        row["false_bin"] = 0
        obs = recordings[row["track"]]
        row["first_bin"] = int(obs[0]["why"]=="clear")
        row["any_move"] = int(flag(row,"arrivals")>0)
        row["active_bin"] = row["any_move"]*flag(row,"seen")
        row["active_done"] = row["any_move"]*flag(row,"complete")
        row["grip_loss"] = flag(row,"lost")
        row["pad_return"] = int(bool(flag(row,"recontact") or flag(row,"recontacts")))
        row["false_done"] = int(flag(row,"verified") and not flag(row,"physical"))
        row["initial_ms"] = float(obs[0]["ms"])
        row["observe_ms"] = sum(float(o["ms"]) for o in obs)
        row["look_n"] = sum(o["state"]=="OBSERVE" for o in obs)-1
        row["spread_multi_mm"] = max((float(o["spread_mm"]) for o in obs if flag(o,"support")>1),default=None)
        if flag(row,"seen"):
            row["dest_err_mm"] = 1000*np.hypot(float(row["pose_x"])-float(row["dest_x"]),
                                                float(row["pose_y"])-float(row["dest_y"]))
            row["false_bin"] = int(row["dest_err_mm"]>10 or row.get("bin_kind")!=row["shape"])
    pool = rows+[dict(r,group="wide") for r in rows if r["group"] in ("bin","cube","both")]
    for (g,k),v in split(pool,("group","policy")):
        common = dict(group=g,policy=k)
        for metric,entry in checks.items():
            for denom in (["all",entry] if entry else ["all"]):
                use = [r for r in v if denom=="all" or seen(r,denom)]
                stats.append(dict(**common,metric=metric,scope=denom,
                                  **rate(sum(flag(r,metric) for r in use),len(use))))
        for metric in (*GAUGES,"moves","arrivals","move_s","travel_rad","dest_err_mm","initial_ms",
                       "observe_ms","look_n","look_clearance","spread_multi_mm","v_peak","a_peak"):
            xs = [float(r[metric]) for r in v if r.get(metric) not in (None,"")]
            costs.append(dict(**common,metric=metric,**measurements(xs)))
        for (cat,state,reason),cell in split(v,("category","failure","reason")):
            failures.append(dict(**common,category=cat,state=state,reason=reason,n=len(cell),
                                 seeds=" ".join(r["seed"] for r in cell)))
    metrics = ("track","category","first_bin","any_move","active_bin","active_done",
               "look_n","initial_ms","observe_ms","spread_multi_mm","dest_err_mm","false_start",
               "false_bin","false_done","pad_return","grip_loss")
    write(OUT,"diagnostics.csv",[{k:r.get(k) for k in metrics} for r in rows])
    for (g,),cell in split(pool,("group",)):
        table = {(r["seed"],r["policy"]):r for r in cell}
        seeds = sorted({r["seed"] for r in cell})
        for p,q in ("AB","AC","AD","AE","BC","BD","BE","CD","CE","DE"):
            for name in STAGES:
                changes = [flag(table[s,q],name)-flag(table[s,p],name) for s in seeds]
                keys = {k:[s for s,n in zip(seeds,changes) if n==k] for k in (-1,1)}
                pairs.append(dict(group=g,before=p,after=q,metric=name,n=len(seeds),
                    gain=len(keys[1]),loss=len(keys[-1]),delta_pp=100*np.mean(changes),
                    recovered=" ".join(keys[1]),lost=" ".join(keys[-1])))
    for key,table in (("rates",stats),("pairs",pairs),("failures",failures),("costs",costs)):
        write(OUT,key+".csv",table)
    return stats


def timeline():
    out = []
    for (track,),events in split(read(OUT/"events.csv"),("track",)):
        events.sort(key=lambda e:int(e["index"]))
        for a,b in zip(events,events[1:]):
            out.append(dict(track=track,state=a["state"],next_state=b["state"],
                       delta_sim=float(b["sim_s"])-float(a["sim_s"]),delta_wall=b["wall_s"],
                       steps=int(b["commands"])-int(a["commands"])))
    write(OUT,"timing.csv",out)


def shadow():
    rows = [r for r in read(OUT/"dev2_plans.csv") if r.get("shadow")=="1"]
    summary = []
    for (key,),v in split(rows,("method",)):
        summary.append(dict(method=key,**rate(sum(flag(r,"planned") for r in v),len(v)),
            median_ms=np.median([float(r["plan_ms"]) for r in v]),causes=dict(Counter(r["status"] for r in v))))
    return summary


def plots(rows,stats,demo,methods):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    def save(fig,filename):
        fig.tight_layout()
        fig.savefig(FIG/(filename+".png"),dpi=140,bbox_inches="tight")
        plt.close(fig)

    colors = ["#415470","#007c72","#b75222","#7345ae","#1655b7"]
    rates = {(r["group"],r["policy"],r["metric"]):r["rate"]
             for r in stats if r["scope"]=="all"}
    fig,axes = plt.subplots(1,2,figsize=(13,5))
    for ax,g in zip(axes,("narrow","wide")):
        for (m,label),color in zip(METHODS.items(),colors):
            ax.plot(np.arange(len(STAGES)),[100*rates[g,m,s] for s in STAGES],"o-",
                    color=color,label=m+" "+label,ms=4,lw=1.6)
        ax.set_xticks(range(len(STAGES)),STAGES,rotation=52,ha="right")
        ax.set(title=g+"   |   n="+("30" if g=="narrow" else "90")+" per method",ylim=(-3,104),
               ylabel="All attempts (%)")
        ax.grid(axis="y",alpha=.25)
    axes[0].legend(fontsize=8,loc="lower left")
    save(fig,"stages")
    fig,axes = plt.subplots(2,3,figsize=(12,7.2))
    for i,m in enumerate("AE"):
        for j,g in enumerate(("cube","bin","both")):
            v = [r for r in rows if r["policy"]==m and r["group"]==g]
            prefix = "cube" if g=="cube" else "dest"
            x,y = [1000*np.array([float(r[prefix+"_"+k]) for r in v]) for k in "xy"]
            counts = np.histogram2d(y,x,bins=(np.arange(-300,301,75),np.arange(0,301,60)))
            n,(a,b) = counts[0],counts[1:]
            k = np.histogram2d(y,x,bins=(a,b),weights=[flag(r,"complete") for r in v])[0]
            ax = axes[i,j]
            ax.set_facecolor("#eef1f6")
            im = ax.pcolormesh(b,a,np.divide(k,n,out=np.full_like(k,np.nan),where=n>0),
                               cmap="YlGnBu",vmin=0,vmax=1)
            for l,h in zip(*np.where(n)):
                ax.text(b[h]+30,a[l]+37.5,f"{int(k[l,h])}/{int(n[l,h])}",ha="center",va="center",
                        fontsize=9,color="white" if k[l,h]/n[l,h]>.55 else "black")
            ax.set(title=f"{m} / {g} random",xlabel=prefix+" X (mm)",ylabel=prefix+" Y (mm)")
    save(fig,"space")
    views = read(OUT/"dev1_matrix.csv")
    looks = read(OUT/"dev1_trials.csv")
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12,4.5))
    for kind,color,shift in zip(("simple","pooled","ready"),colors,(-.26,0,.26)):
        config = ("T","TF","TW","TFW","TSS")
        values = [sum((r["pooled"]=="clear" if kind=="pooled" else flag(r,kind))
                      for r in views if r["config"]==c and r["case"] in ("clean","hard")) for c in config]
        ax.bar(np.arange(5)+shift,values,.25,color=color,label=kind)
    ax.set(xticks=range(5),xticklabels=config,ylabel="Pass count / 13",ylim=(0,14),
           title="Development | overhead, front, wrist, sides")
    ax.legend()
    angles = ["-.35","+.35","-.70","+.70","-1.05","+1.05","-1.40","+1.40","- / +","cost"]
    for j in range(10):
        v = [r for r in looks if r["policy"]==str(j)]
        bx.bar(j,sum(flag(r,"seen") for r in v),color=colors[j%2])
    bx.set_xticks(range(10),angles,rotation=45)
    bx.set(title="Development | first movement cost",ylabel="Recovered / 6",ylim=(0,6))
    times = read(OUT/"dev1_looks.csv")
    aux = bx.twinx()
    aux.plot(range(10),[np.median([float(r["planned_s"]) for r in times
              if r["track"].endswith("_"+str(j)) and flag(r,"arrived") and float(r["angle"])])
              for j in range(10)],"o-",color="#e15d29")
    aux.set(ylabel="Median outbound sim seconds",ylim=(0,2))
    save(fig,"views")
    if methods:
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        for ax,field,ylabel in zip(axes,("rate","median_ms"),("Approval fraction","Plan time (ms)")):
            ax.bar([r["method"] for r in methods],[r[field] for r in methods],color=colors)
            ax.set(ylabel=ylabel,title="Matched transport probes (development)")
        save(fig,"planning")
    probes = read(OUT/"dev5_plans.csv")
    fig,(a,b) = plt.subplots(1,2,figsize=(11.8,4))
    for j,(_,cell) in enumerate(split(probes,("seed",))):
        by_camera = {r["camera"]:r for r in cell}
        margins = [float(by_camera[k]["start_mm"]) for k in ("top","minus")]
        a.plot([j,j],margins,color="#bbc3ce",zorder=1)
        for idx,y in enumerate(margins):
            a.scatter(j,y,c=colors[1+idx],s=38,zorder=2,
                      label=None if j else ("Overhead","Y -170 mm")[idx])
        b.bar(j,float(by_camera["minus"]["near_mm"]),color=colors[2])
    a.axhline(0,color="#415470",ls="--",lw=.8)
    a.set(title="Start clearance after margins",ylabel="Signed clearance (mm)",ylim=(-58,45))
    a.legend(loc="center",ncol=2,fontsize=8)
    b.set(title="Nearest obstacle centre to held cube (audit)",ylabel="Horizontal distance (mm)",ylim=(0,7))
    for ax in (a,b):
        ax.set_xticks(range(12))
        ax.set_xlabel("Development seed offset from 3151000")
    save(fig,"obstacles")
    track = f"{demo[0]}_{demo[1]}_{demo[2]}"
    frames = [i for i in read(OUT/("dev3_readings.csv" if demo[0]=="link" else "readings.csv")) if i["track"]==track and i["silhouettes"]]
    fig,axes = plt.subplots(1,len(frames),figsize=(5*len(frames),4),squeeze=False)
    for ax,r in zip(axes.flat,frames):
        labels = np.array(list(r["silhouettes"]),int).reshape(48,64)
        ax.imshow(labels,vmin=0,vmax=3,cmap=ListedColormap(["#eef1f6","#324964","#f67b37","#ac476b"]))
        ax.set_title(f"t={float(r['stamp']):.2f}s   top: {r['top']}")
        ax.axis("off")
    fig.suptitle(track+"   |   arm reference (blue) and observed rim (orange)")
    save(fig,"occlusion")


def main():
    tracks = load()
    demo = example(tracks)
    rows = read(OUT/"trials.csv")
    stats = assess(rows)
    plans = shadow()
    timeline()
    plots(rows,stats,demo,plans)
    summary = dict(demo=demo,shadow=plans,rates=[x for x in stats if x["scope"]=="all" and
                   x["metric"] in (*STAGES,"look_ok","false_start","false_bin","wrong","unexpected",
                                  "recontact","drop","collision")])
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Verified",len(tracks),"example",demo)


if __name__=="__main__":
    main()
