"""Read only archived CSVs and portable playback data. Never run a controller."""
import json
import sys
from collections import Counter
import numpy as np
from phase09_payload_archive import OUT,FIG,read,write,load
from phase09_payload_protocol import TEST,POLICIES
from phase09_range_report import rate,flag,seen,split,measurements,CHECKS,GAUGES

BLUE = "#2166a2"
GREEN = "#00866e"
ORANGE = "#cf5632"


def save(fig,name,title):
    from matplotlib import pyplot as plt
    fig.suptitle(title,fontsize=15,fontweight="bold")
    for ax in fig.axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG/(name+".png"),dpi=145,bbox_inches="tight")
    plt.close(fig)


def baseline():
    base = OUT.parent/"phase09-sight-v1"
    rows = [r for r in read(base/"trials.csv") if r["group"] in TEST]
    assert len(rows)==600
    status = {r["track"]:r for r in read(base/"readings.csv") if r["state"]=="VERIFY_DESTINATION"}
    lookup = {(r["seed"],r["policy"]):r for r in rows}
    lost,cameras = [],[]
    for r in rows:
        if r["policy"]!="E":
            continue
        if r["group"]=="narrow" and flag(lookup[r["seed"],"A"],"complete") and not flag(r,"complete"):
            lost.append(r)
        if flag(r,"hold"):
            s = status[r["track"]]
            cameras.append(dict(seed=r["seed"],group=r["group"],chosen=s["selected"],top=s["top"],
                                reason=r["reason"],plan_failure=int(r["failure"]=="PLAN_TRANSPORT")))
    write(OUT,"previous_losses.csv",lost)
    write(OUT,"previous_views.csv",cameras)
    return dict(lost=Counter(r["reason"] for r in lost),views={k:rate(sum(r["plan_failure"] for r in a),len(a))
                 for (k,),a in split(cameras,("chosen",))})


def model():
    select = read(OUT/"ridge_selection.csv")
    errors = read(OUT/"ridge_errors.csv")
    out = []
    for (pool,k),cell in split(select,("pool","key")):
        chosen = min(cell,key=lambda x:(int(x["failures"]),float(x["mean_valid_deg"] or "inf")))
        for part in ("val","offline"):
            rows = [r for r in errors if r["pool"]==pool and r["key"]==k and
                    r["alpha"]==chosen["alpha"] and r["split"]==part]
            for seg in ("all","lower","close"):
                sub = [r for r in rows if seg=="all" or r["stage"]==seg]
                scores = {f:float(np.mean([float(r[f]) for r in sub if r[f]]))
                          for f in ("rmse_deg","tcp_mm",*(f"mae{j}" for j in range(6)))}
                out.append(dict(pool=pool,key=k,split=part,stage=seg,alpha=chosen["alpha"],
                    invalid=sum(not flag(r,"valid") for r in sub),n=len(sub),**scores))
    write(OUT,"scores.csv",out)
    return out


def negative():
    results = []
    for job in ("guard","safety"):
        data = read(OUT/(job+"_controls.csv"))
        for (m,),a in split(data,("mode",)):
            for label in ("clean","negative"):
                v = [r for r in a if (r["case"]=="clean")== (label=="clean")]
                results.append(dict(sample=job,gate=m,case=label,
                    **rate(sum(flag(r,"pass_gate") for r in v),len(v)),
                    **{n:sum(flag(r,n) for r in v) for n in ("robot","robot_matched","payload",
                         "filtered","external","deleted","raw","residual")},
                    median_ms=float(np.median([float(r["ms"]) for r in v]))))
    write(OUT,"ablation.csv",results)
    return results


def roles():
    results = []
    for job in ("guard","safety"):
        data = read(OUT/(job+"_controls.csv"))
        for label in ("clean","negative"):
            v = [r for r in data if (r["case"]=="clean")== (label=="clean")]
            for key,rule in (("selected","A"),("top_shadow","A"),("top_veto","A"),
                             ("union_raw","A"),("local_filter","D"),("fused_filter","E")):
                group = [r for r in v if r["mode"]==rule]
                ok = 0
                for r in group:
                    good = flag(r,"pass_gate")
                    if key=="top_shadow":
                        good = r["reason"] in ("clear","raw") and not flag(r,"top")
                    if key in ("top_veto","union_raw"):
                        good = good and not flag(r,"raw")
                    ok += good
                results.append(dict(sample=job,role=key,case=label,**rate(ok,len(group))))
    write(OUT,"roles.csv",results)


def diagnostics():
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True,parents=True)
    base = baseline()
    parts = read(OUT/"pixels_parts.csv")
    roles()
    scores = model()
    ablation = negative()
    base.update(pixels=sum(flag(r,"n") for r in parts),components=len(parts),
                safety=[r for r in ablation if r["sample"]=="safety" and r["gate"]=="E"])
    (OUT/"diagnosis.json").write_text(json.dumps(base,indent=2)+"\n")
    fig,ax = plt.subplots(1,2,figsize=(11,4))
    for i,r in enumerate(parts):
        ax[0].scatter(float(r["xy_mm"]),float(r["clear_mm"]),s=flag(r,"n")*2,color=BLUE,alpha=.7)
    ax[0].axhline(0,color="k",lw=.8)
    ax[0].set(xlabel="Box centre vs cube XY (mm)",ylabel="Signed start margin (mm)",
              title="13 components, 594 cube pixels")
    for j,label in enumerate(("clean","negative")):
        vals = [r for r in ablation if r["sample"]=="safety" and r["case"]==label]
        bars = ax[1].bar(np.arange(5)+.36*j,[100*r["rate"] for r in vals],.36,
                        label=("Normal","Hazard")[j],color=(GREEN,ORANGE)[j])
        ax[1].bar_label(bars,labels=[f"{r['k']}/{r['n']}" for r in vals],fontsize=8)
    ax[1].set_xticks(np.arange(5)+.18,["Raw","FK","Held","Veto","Fusion"])
    ax[1].set(ylabel="Gate passed (%)",ylim=(0,121),title="Independent observation controls")
    ax[1].legend(ncols=2,fontsize=8)
    save(fig,"safety","What did the camera classify as an obstacle?")
    fig,axes = plt.subplots(1,3,figsize=(13,4.5))
    all_data = read(OUT/"ridge_features.csv")
    for k,c,label in zip(("prior","train","val","offline"),(BLUE,GREEN,"#8e59ad",ORANGE),
                         ("Original","Wide","Validation","Prediction test")):
        a = [r for r in all_data if r["split"]==k and r["stage"]=="lower"]
        for ax,x,y,s in zip(axes,("x","dx","q0"),("y","dy","q4"),(1000,1000,1)):
            ax.scatter([s*float(r[x]) for r in a],[s*float(r[y]) for r in a],
                       label=f"{label} ({len(a)})",edgecolors="white",s=40,c=c,alpha=.8)
    for ax,x,y,title in zip(axes,("X (mm)","dX (mm)","Base (rad)"),("Y (mm)","dY (mm)","Roll (rad)"),
                            ("Absolute","Goal minus TCP","Joint configuration")):
        ax.set(xlabel=x,ylabel=y,title=title)
    axes[0].legend(fontsize=8)
    save(fig,"features","State at the start of precision descent")
    fig,axes = plt.subplots(1,2,figsize=(11,4.5))
    for i,(pool,label) in enumerate(zip(("prior17","wide17","wide_all","mixed"),
                                        ("Original 17","Wide 17","Wide 28","Mixed 45"))):
        a = [r for r in scores if r["pool"]==pool and r["split"]=="offline" and r["stage"]=="all"]
        for ax,f in zip(axes,("rmse_deg","tcp_mm")):
            ax.bar(np.arange(5)+.2*i,[r[f] for r in a],.19,label=label,
                   color=[BLUE,"#67a7d0",GREEN,ORANGE][i])
            ax.set_yscale("log")
            ax.set_xticks(np.arange(5)+.3,["Base XY","TCP","Tool","Stage","Residual"])
    axes[0].set_ylabel("Mean segment RMSE (deg, log)")
    axes[1].set_ylabel("FK endpoint error (mm, log)")
    axes[0].legend(fontsize=8,ncols=2)
    save(fig,"errors","Held-out expert input   /   9 scenes, 18 segments")


def integrated():
    tracks = load()
    records = []
    for (g,s,k),track in tracks.items():
        r = track["meta"].copy()
        readings = track["readings"]
        initial = [x for x in readings if x["state"]=="OBSERVE"]
        dest = initial[-1]
        err = (1000*np.hypot(float(dest["x"])-float(r["dest_x"]),float(dest["y"])-float(r["dest_y"]))
               if flag(r,"seen") else None)
        r.update(transport_plan=int(seen(r,"TRANSPORT")),safe_stop=int(r["stop"]=="SAFE_STOP"),
                 first_bin=int(initial[0]["why"]=="clear"),dest_err_mm=err,
                 false_bin=int(err is not None and (err>10 or dest["name"]!=r["shape"])),
                 any_move=int(flag(r,"arrivals")>0),active_done=int(flag(r,"arrivals")>0 and flag(r,"complete")),
                 observe_ms=sum(float(x["ms"]) for x in readings),
                 clean_boxes=int(bool(r.get("filter_gate")=="clear")),
                 bad_start=int(seen(r,"APPROACH") and not flag(r,"selected")),
                 false_done=int(flag(r,"verified") and not flag(r,"physical")),
                 pad_return=int(bool(flag(r,"recontact") or flag(r,"recontacts"))))
        records.append(r)
    rows = [r for r in records if r["group"] in TEST and int(r["seed"])>=3171000]
    derived = ("track","transport_plan","safe_stop","first_bin","dest_err_mm","false_bin",
               "any_move","active_done","observe_ms","clean_boxes","bad_start","false_done","pad_return")
    write(OUT,"diagnostics.csv",[{f:r[f] for f in derived} for r in records])
    write(OUT,"regression.csv",[r for r in records if r not in rows])
    methods = sorted({r["policy"] for r in rows})
    metrics = {**CHECKS,"seen":None,"home_clear":None,"transport_plan":"PLAN_TRANSPORT",
               "first_bin":None,"false_bin":None,"any_move":None,"active_done":"any_move",
               "false_done":None,"bad_start":None,"pad_return":None,"lost":None}
    stats,costs,losses,pairs = [],[],[],[]
    by_seed = {(int(r["seed"]),r["policy"]):r for r in rows}
    pool = rows+[dict(r,group="wide") for r in rows if r["group"]!="narrow"]
    pool += [dict(r,group="all") for r in rows]
    for (g,k),v in split(pool,("group","policy")):
        common = dict(group=g,policy=k)
        for metric,entry in metrics.items():
            if not any(metric in r for r in v):
                continue
            for denom in ("all",entry) if entry else ("all",):
                use = [r for r in v if denom=="all" or seen(r,denom)]
                stats.append(dict(**common,metric=metric,scope=denom,
                                  **rate(sum(flag(r,metric) for r in use),len(use))))
        for f in (*GAUGES,"min_mm","filter_ms","forecast_ms","start_mm","v_peak","a_peak",
                  "dest_err_mm","observe_ms","moves","arrivals"):
            vals = [float(r[f]) for r in v if r.get(f) not in (None,"")]
            costs.append(dict(**common,metric=f,**measurements(vals),
                              minimum=min(vals) if vals else None))
        for (state,reason),a in split(v,("failure","reason")):
            losses.append(dict(**common,state=state,reason=reason,n=len(a),
                               seeds=" ".join(r["seed"] for r in a)))
        for before in sorted(set(["A","B",{"D":"C","E":"D","F":"E","G":"E"}.get(k,"A")])):
            if before>=k or before not in methods:
                continue
            def changes(x,y):
                return [r["seed"] for r in v if flag(r,"complete")==y and
                        flag(by_seed[int(r["seed"]),before],"complete")==x]
            gains,lost = changes(0,1),changes(1,0)
            pairs.append(dict(**common,baseline=before,gain=len(gains),lost=len(lost),
                              gains=" ".join(gains),losses=" ".join(lost)))
    for name,data in zip(("stages","costs","failures","pairs"),(stats,costs,losses,pairs)):
        write(OUT,name+".csv",data)
    overall = [r for r in stats if r["scope"]=="all" and r["group"] in ("all","narrow","wide")]
    (OUT/"summary.json").write_text(json.dumps(overall,indent=2,allow_nan=False)+"\n")
    timing = []
    for (track,),events in split(read(OUT/"events.csv"),("track",)):
        events.sort(key=lambda e:int(e["index"]))
        for a,b in zip(events,events[1:]):
            timing.append(dict(track=track,state=a["state"],next_state=b["state"],
                        delta_sim=float(b["sim_s"])-float(a["sim_s"]),delta_wall=b["wall_s"],
                        steps=int(b["commands"])-int(a["commands"])))
    write(OUT,"timing.csv",timing)
    return tracks,stats


def plots(tracks,stats):
    from matplotlib import pyplot as plt
    from phase09_payload_viewer import best,colors,cloud
    from matplotlib.patches import Rectangle
    methods = sorted({k for g,s,k in tracks})
    fig,axes = plt.subplots(1,2,figsize=(13,5))
    for a,g in zip(axes,("narrow","wide")):
        for j,k in enumerate(methods):
            def score(field):
                return next(x for x in stats if x["scope"]=="all" and x["policy"]==k
                            and x["metric"]==field and x["group"]==g)
            r = score("complete")
            x = 100*r["rate"]
            a.barh(j,x,color=GREEN if k in "DEG" else BLUE,height=.63)
            a.errorbar(x,j,xerr=[[max(0,x-100*r["lo95"])],[max(0,100*r["hi95"]-x)]],
                       fmt="none",ecolor="#232832",capsize=4)
            a.text(104,j,f"{r['k']}/{r['n']}",va="center")
        a.set_yticks(range(len(methods)),[k+"   "+POLICIES[k] for k in methods])
        a.set(xlim=(0,122),title=g.title(),xlabel="Complete (%) with 95% Wilson interval")
        a.invert_yaxis()
    save(fig,"completion","Independent task completion within 30 s")
    fig,axes = plt.subplots(2,3,figsize=(13,8))
    for axrow,fields in zip(axes,(("cube_x","cube_y"),("dest_x","dest_y"))):
        for ax,k in zip(axrow,("A","B","E" if "E" in methods else methods[-1])):
            rows = [v["meta"] for (g,s,m),v in tracks.items() if m==k and
                    g in ("cube" if fields[0]=="cube_x" else "bin","both") and s>=3171000]
            x,y = [[float(r[f])*1000 for r in rows] for f in fields]
            a = np.arange(-300,301,60)
            n = np.histogram2d(y,x,bins=(a,a))[0]
            ok = np.histogram2d(y,x,bins=(a,a),weights=[flag(r,"complete") for r in rows])[0]
            ax.imshow(np.divide(ok,n,out=np.full_like(n,np.nan),where=n>0),origin="lower",
                      extent=[-300,300,-300,300],cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
            for j,i in zip(*np.nonzero(n)):
                ax.text(a[i]+30,a[j]+30,f"{ok[j,i]:.0f}/{n[j,i]:.0f}",ha="center",va="center",
                        color="white" if ok[j,i]/n[j,i]>.55 else "#2b2b36",fontsize=8)
            ax.set(xlim=(0,300),xlabel="X (mm)",ylabel="Y (mm)",
                   title=f"{POLICIES[k]}  /  {fields[0][:-2]}")
    save(fig,"space","Successful episodes / attempts in each 60 mm cell   |   blank = unsampled")
    # The decision layer always refers to the frozen hold frame.
    example = best(tracks)
    g,s,k = example
    t = tracks[g,s,k]
    if "minus_mask" not in t:
        t = next(v for v in tracks.values() if "minus_mask" in v and v["meta"]["policy"] in "CDE")
    view = max(("minus","top","plus"),key=lambda k:len(t[k+"_raw"]))
    fig,axes = plt.subplots(1,3,figsize=(13,4.3))
    axes[0].imshow(colors(t[view+"_mask"]),vmin=0,vmax=4,cmap="viridis")
    axes[0].set(title="Depth labels at hold",xlabel="u (pixel)",ylabel="v (pixel)")
    xyz,labels = cloud(t,view)
    i = np.argmin(abs(t["time"]-float(t["readings"][-1]["stamp"])))
    center = t["cube"][i,:2]*1000
    for ax,mode in zip(axes[1:],("raw","kept")):
        visible = np.ones(len(xyz),bool) if mode=="raw" else labels==3
        ax.scatter(*((xyz[visible,:2]*1000).T),color=ORANGE,s=12,label="External candidate")
        sel = (labels==2)|(labels==4)
        if mode=="kept":
            ax.scatter(*((xyz[sel,:2]*1000).T),color=GREEN,s=12,label="Held surface")
        for x,y,rx,ry,h in t[view+"_"+mode]*1000:
            ax.add_patch(Rectangle((x-rx,y-ry),2*rx,2*ry,fill=False,color=ORANGE,lw=2))
        ax.scatter(*center,c="black",marker="+",s=80,label="Cube centre (audit)")
        ax.set(xlim=center[0]+np.array([-40,40]),ylim=center[1]+np.array([-40,40]),
               xlabel="X (mm)",ylabel="Y (mm)",title="Raw AABB" if mode=="raw" else "Residual AABB")
        ax.legend(fontsize=8,loc="lower right")
    save(fig,"cloud",f"Post-lift snapshot   |   {t['meta']['track']}   |   camera {view}")
    (OUT/"example.json").write_text(json.dumps(dict(group=g,seed=s,policy=k),indent=2)+"\n")


if __name__=="__main__":
    diagnostics()
    if "--diagnostics" not in sys.argv:
        plots(*integrated())
