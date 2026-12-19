"""Matched attribution on saved releases. No fitting and no changes to admission rules."""
from statistics import mean
import numpy as np
from phase09_range_report import flag, split
from phase10_archive import ROOT, OUT, FIG, read, save
from phase10_report import plt, done, ci, BLUE, GREEN, ORANGE
from phase10_baseline import read_audit


def midpoint():
    """Check the same six 10d validation scenes against a non-learned residual midpoint."""
    neutral = read(OUT/"hybrid_midpoint_trials.csv")
    data = read(ROOT/"results/phase10-residual-v1/validation.csv")
    assert len(neutral)==6
    rows = []
    for z in neutral:
        sample = [r for r in data if r["seed"]==z["seed"] and r["policy"] in ("E","G","R")]
        assert len(sample)==3 and z["policy"]=="Z"
        for r in sample:
            assert (r["initial"],r["scene"])==(z["initial"],z["scene"])
            assert r["lower_prefix"]==z["lower_prefix"]
        for r in sample+[z]:
            rows.append({k:r.get(k,"") for k in
                 ("seed","policy","group","lower_delta","close_delta","bilateral","peak_pad_n",
                  "prelift_push_mm","slip_mm","hold","verified","complete","strict_complete","reason")})
    save(OUT/"midpoint.csv",rows)


def attribute(test,regression):
    history = read_audit()
    misses = [r for r in regression if int(r["seed"]) in set(history["failed"])]
    contrasts = []
    for purpose,sample,arms in (("new",test,("DO","DP","OP","PQ","QK","PJ","PL","ET","IT","ER","GR")),
                                 ("missed",misses,("OP","PQ","QK","OU","UQ","UV","VX","XK","QX"))):
        for a,b in arms:
            records = {(r["seed"],r["policy"]):r for r in sample}
            if not all(any(k==key for _,k in records) for key in (a,b)):
                continue
            for s in sorted({s for s,_ in records}):
                x,y = records[s,a],records[s,b]
                row = dict(set=purpose,seed=s,base=a,method=b,group=x["group"],
                    same_rollout=int(x["sha256"]==y["sha256"]),
                    base_action=x.get("action",""),chosen=y.get("action",""),
                    rescan=y.get("rescan",""),route=y.get("route_action",""),
                    last_method=y.get("final_method",""),original=x["reason"],final=y["reason"])
                for metric in ("selected","hold","plan_planned","transfer","verified","complete","strict_complete"):
                    row[metric] = flag(y,metric)-flag(x,metric)
                contrasts.append(row)
    save(OUT/"effects.csv",contrasts)
    interventions = []
    for subset,batch in (("missed",misses),("new",test)):
        for (k,),v in split(batch,("policy",)):
            for key in ("action","rescan","route_action","final_method"):
                for (choice,),data in split([r for r in v if r.get(key)],(key,)):
                    interventions.append(dict(set=subset,policy=k,feature=key,value=choice,
                        **ci(sum(flag(r,"complete") for r in data),len(data)),
                        **{m:sum(flag(r,m) for r in data) for m in ("selected","plan_planned","hold","transfer","verified")},
                        duration=mean(float(r["duration"]) for r in data)))
    save(OUT/"interventions.csv",interventions)
    missing = {}
    for (s,),v in split(misses,("seed",)):
        missing[s] = {r["policy"]:r for r in v}
    methods = [k for k in "OPQK" if all(k in d for d in missing.values())]
    assert len(missing)==73 and methods
    old = [r for r in read(ROOT/"results/phase09-payload-v1/trials.csv") if r["seed"] in missing]
    stages = ("selected","plan","bilateral","hold","transfer","verified","complete")
    stage_names = ["Target","Plan","Contact","Hold","Carry","Sensor","HOME"]
    prev = {s:max(sum(flag(r,k) for k in stages) for r in old if r["seed"]==s) for s in missing}
    order = sorted(missing,key=lambda s:(prev[s],int(s)))
    fig,(ax,bx) = plt.subplots(2,1,figsize=(12,5.8),gridspec_kw={"height_ratios":[3,2]})
    x = np.arange(len(stages))
    for i,k in enumerate(methods):
        counts = [sum(flag(d[k],m) for d in missing.values()) for m in stages]
        bars = ax.bar(x+(i-(len(methods)-1)/2)*.18,counts,width=.178,
               label=dict(O="Visibility",P="PPO",Q="PPO + rescan",K="+ routing")[k],
               color=["#91a8bf",BLUE,GREEN,ORANGE][i])
        ax.bar_label(bars,padding=1,fontsize=9)
    ax.set(xticks=x,xticklabels=stage_names,ylabel="Scenes (of 73)")
    ax.set_ylim(0,max(4,ax.get_ylim()[1]*1.34))
    ax.legend(frameon=False,ncol=4,loc="upper right")
    grid = [[prev[s] for s in order]]+[[sum(flag(missing[s][k],m) for m in stages)
                                          for s in order] for k in methods]
    bx.grid(False)
    heat = bx.imshow(grid,aspect="auto",cmap="YlGnBu",vmin=0,vmax=7)
    bx.set(yticks=range(len(methods)+1),yticklabels=["Old best"]+methods,
           xlabel="Same 73 scenes, ordered by previous milestone count",xticks=[])
    fig.colorbar(heat,ax=bx,label="Criteria met",ticks=range(8),pad=.01)
    done(fig,FIG/"recovery.png","All seven earlier controllers failed  /  regression only")
    save(OUT/"milestones.csv",[dict(seed=s,previous_max=prev[s],
          **{k:grid[i+1][j] for i,k in enumerate(methods)}) for j,s in enumerate(order)])


def penalties():
    data = read(OUT/"cost_sensitivity.csv")
    group = sorted({r["policy"] for r in data})
    columns = list(dict.fromkeys(r["name"] for r in data))
    lookup = {(r["policy"],r["name"]):float(r["mean_penalty"]) for r in data}
    x = np.array([[lookup[k,m] for m in columns] for k in group])
    fig,ax = plt.subplots(figsize=(10,6))
    ax.grid(False)
    ax.imshow(x,cmap="Oranges",vmin=0,vmax=max(.03,x.max()*1.18),aspect="auto")
    ax.set(yticks=range(len(group)),yticklabels=group,xticks=range(len(columns)),xticklabels=columns)
    for (i,j),v in np.ndenumerate(x):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.7*x.max() else "#2b2c30")
    done(fig,FIG/"penalty.png","Change in mean return if cost weight = 1  /  debit magnitude, no retraining")


def transport_pairs(tracks):
    """Compare the strategy only if both episodes actually start the same transfer."""
    plans = {r["track"]:r for r in read(OUT/"decisions_plans.csv")
             if r["method"] in {"B","C","D","R192"} and r["planned"]=="1"}
    events = {(r["track"],r["state"]):int(r["commands"])
              for r in read(OUT/"decisions_events.csv")}
    matched = []
    for (g,s,k),p in tracks.items():
        if k!="P" or (g,s,"K") not in tracks:
            continue
        ref = tracks[g,s,"K"]
        a,b = p["meta"],ref["meta"]
        start = events.get((a["track"],"TRANSPORT"))
        if start is None or events.get((b["track"],"TRANSPORT"))!=start:
            continue
        frame,extra = divmod(start,20)
        if extra or not all(np.array_equal(p[f][:frame+(f!="command")],
                                          ref[f][:frame+(f!="command")])
                            for f in ("q","velocity","cube","command")):
            continue
        row = dict(seed=s,group=g,split="new" if 3411000<=s<=3414029 else "regression",
                   prefix_frames=frame)
        for prefix,m in (("p",a),("k",b)):
            pl = plans[m["track"]]
            row[prefix+"_method"] = pl["method"]
            for key in ("complete","steps","physical","strict_complete"):
                row[prefix+"_"+key] = int(m[key])
            for key in ("frames","clear_mm","path_m","plan_ms"):
                row[prefix+"_"+key] = float(pl[key])
        matched.append(row)
    save(OUT/"routes.csv",matched)
    pair, = [r for r in matched if r["seed"]==53]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={"width_ratios":[1,1.7]})
    lines,labels = [],[]
    for j,(name,k,col) in enumerate((("Height waypoint","P",BLUE),("RRT-Connect","K",GREEN))):
        path = tracks["old",53,k]
        m = path["meta"]
        tag = m["track"]
        pts = [events[tag,state]/600 for state in ("TRANSPORT","VERIFY_FREE_SPACE","RETURN_HOME")]
        points = path["cube"][int(pts[0]*30):int(pts[1]*30)+1,:3]*1000
        ax.plot(points[:,1],points[:,2],lw=2,c=col,label=name)
        ax.scatter(points[[0,-1],1],points[[0,-1],2],color=col,s=28)
        end = m["steps"]
        pts.append(int(end)/600)
        for i,(stage,color) in enumerate((("Transport",col),("Placement + verification","#b8c5d2"),
                                          ("HOME","#8261a9"))):
            bar = bx.barh(j,pts[i+1]-pts[i],left=pts[i],height=.48,color=color)
            if i==0 or j==0:
                labels.append(name if i==0 else stage)
                lines.append(bar)
            bx.text((pts[i]+pts[i+1])/2,j,f"{pts[i+1]-pts[i]:.2f}s",va="center",
                    ha="center",color="white" if i!=1 else "#15202b",fontsize=9)
        bx.text(pts[-1],j-.34,"Timeout" if k=="P" else f"Complete at {pts[-1]:.2f}s",
                color=ORANGE if k=="P" else GREEN,ha="right",va="center")
    ax.set(xlabel="Cube Y (mm)",ylabel="Cube center Z (mm)",title="Measured movement")
    ax.legend(frameon=False,fontsize=9)
    ax.invert_xaxis()
    bx.axvline(30,ls="--",c=ORANGE,lw=1)
    bx.set(yticks=[0,1],yticklabels=["P","K"],xlim=(10,30.6),ylim=(1.62,-.6),
           xlabel="Time since first command (s)",title="Same trajectory to 10.30 s")
    bx.legend(lines,labels,frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.43),fontsize=9)
    done(fig,FIG/"seed53.png","Seed 53  /  25 fewer transport frames, less planned clearance")


def paired_changes():
    """Separate matched flips from the marginal success rate for the frozen 10h arms."""
    pairs = {(r["base"],r["candidate"]):r for r in read(OUT/"pairs.csv")
             if r["group"]=="all" and r["metric"]=="complete"}
    comparisons = [
        ("AD","Multi-view"),("DE","Placement preview"),("DO","First view rule"),
        ("OP","PPO vs rule"),("PQ","Confirm target"),("QK","Route ranking"),
        ("AK","Combined vs FSM"),("EF","ACT jaw"),("EI","Diffusion jaw"),
        ("IT","Transfer vs sim*"),("ET","Transfer vs E"),("EH","Goal BC"),
        ("EG","Residual BC"),("ER","Residual PPO"),("GR","PPO vs BC residual"),
        ("PJ","PPO + ACT jaw"),("PL","PPO + Diffusion jaw")]
    labels,changed = [],[]
    for (a,b),title in comparisons:
        if (a,b) not in pairs:
            continue
        r = pairs[a,b]
        assert int(r["n"])==120
        labels.append(f"{a} → {b}    {title}")
        changed.append((int(r["gain"]),int(r["loss"])))
    y = np.arange(len(changed))
    plus,minus = np.array(changed).T
    fig,ax = plt.subplots(figsize=(11,7.8))
    ax.grid(axis="y",visible=False)
    ax.axvline(0,color="#b1bfc9",lw=1)
    ax.barh(y,-minus,color=ORANGE,label="Previously complete, now failed")
    ax.barh(y,plus,color=GREEN,label="Previously failed, now complete")
    for j,(p,n) in enumerate(changed):
        ax.text(-n-.4,j,str(-n),ha="right",va="center",c=ORANGE)
        ax.text(p+.4,j,f"+{p}",va="center",c=GREEN)
        ax.text(max(plus)+5.5,j,f"{p-n:+d}",ha="center",va="center",weight="bold")
    ax.text(max(plus)+5.5,-.81,"Net",ha="center",va="center",fontsize=9)
    ax.set(xlim=(-max(minus)-4,max(plus)+7.8),ylim=(len(labels)-.45,-1.2),yticks=y,yticklabels=labels,
           xlabel="Episodes  /  * different training budgets and sample sizes")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
    done(fig,FIG/"changes.png","Who gained and who lost?  /  same 120 scenes, including safety stops")
