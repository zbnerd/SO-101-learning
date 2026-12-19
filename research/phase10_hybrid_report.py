"""10l. Compare signed paired outcomes from completed jobs. No trial selection."""
from collections import Counter,defaultdict
import csv
import json
from statistics import mean

import numpy as np
from phase10_hybrid_archive import load,matched
from phase10_hybrid_baseline import OUT,FIG,write,csv_rows,winners,interval,transition
from phase10_hybrid_protocol import BASE,GROUPS,RESIDUAL,MIX,ADDITIONAL

STAGES = "selected plan descended bilateral hold transfer physical verified withdraw home complete".split()
SCORES = "first strict_complete incident collision drop recontacts wrong unexpected delegated".split()
LABELS = {"A":"Classical","D":"Multi-view","E":"Forecast","scratch":"Scratch 17",
          "transfer":"Transfer 17","jaw_ppo":"+ PPO","jaw_sac":"+ SAC",
          "select":"Selector","hybrid":"Combined"}
TAGS = ("control","diffusion","residual","selector","scale")


def read_all():
    tracks = {}
    plans = defaultdict(float)
    for tag in TAGS:
        if not (OUT/(tag+"_run.json")).exists():
            continue
        block = load(tag)
        assert tracks.keys().isdisjoint(block)
        tracks.update(block)
        f = OUT/(tag+"_plans.csv")
        if f.exists():
            for r in csv_rows(f):
                plans[r["track"]] += float(r["plan_ms"] or 0)
    cases = matched(tracks)
    assert set(BASE)<=cases[min(cases)].keys()
    for _,d in tracks.items():
        r = d["meta"]
        r["planner_ms"] = plans.get(r["track"])
    return cases


def overlap(cases):
    seeds = set(cases)
    hashes = {r[key] for group in cases.values() for r in group.values() for key in ("initial","scene")}
    assert not seeds.intersection(range(3101000,3101100))
    result = []
    for f in sorted(OUT.parent.glob("phase*/*.csv")):
        if f.parent==OUT and f.name!="pilot_trials.csv":
            continue
        with f.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if not ("seed" in fields and fields.intersection({"initial","scene"})):
                continue
            ledger = set()
            for r in reader:
                if r["seed"] and r["seed"].isdigit():
                    ledger.add(int(r["seed"]))
                assert hashes.isdisjoint((r.get("initial"),r.get("scene"))),f
            assert seeds.isdisjoint(ledger),f
            result.append(dict(file=f.relative_to(OUT.parent),seeds=len(ledger),overlap=0))
    return result


def number(r,k):
    return int(r.get(k) or 0)


def summary(g,k,rows):
    n = len(rows)
    total = lambda key:sum(number(r,key)>0 for r in rows)
    vals = {x:total(x) for x in STAGES+SCORES}
    lo,hi = interval(vals["complete"],n)
    calls = sum(number(r,"model_calls") for r in rows)
    extra = {}
    for key in ("work_j","reward","duration","elapsed","mean_pad_n","peak_pad_n","planner_ms",
                "guard_ms","selector_ms","residual_cost"):
        values = [float(r[key]) for r in rows if r.get(key) not in (None,"")]
        extra["n_"+key] = len(values)
        extra["mean_"+key] = mean(values) if values else None
    return dict(group=g,policy=k,n=n,**vals,lo95=lo,hi95=hi,
                recovered=total("complete")-total("first"),model_calls=calls,
                inference_ms=sum(float(r["model_ms"]) for r in rows)/calls if calls else None,
                max_pad=max(float(r["peak_pad_n"] or 0) for r in rows),**extra)


def conditional(g,k,rows):
    active = rows
    for key in STAGES:
        n = len(active)
        active = [r for r in active if number(r,key)]
        lo,hi = interval(len(active),n)
        yield dict(group=g,policy=k,stage=key,at_risk=n,prefix_pass=len(active),
                   conditional=len(active)/n if n else None,lo95=lo,hi95=hi)


def analyze(cases):
    result,paired,stages,reasons,choices,unions = [],[],[],[],[],[]
    for group in (*GROUPS,"wide","all"):
        selected = {s:v for s,v in cases.items() if group=="all" or v["A"]["group"]==group
                    or (group=="wide" and v["A"]["group"]!="narrow")}
        wins = winners(selected)
        union = set.union(*wins.values())
        unions.append(dict(group=group,n=len(selected),union=len(union),
                           baseline_union=len(set.union(*(wins[k] for k in BASE))),
                           missed=sorted(set(selected)-union)))
        for k in wins:
            rows = [p[k] for p in selected.values()]
            result.append(summary(group,k,rows))
            stages.extend(conditional(group,k,rows))
            counts = Counter((r["failure"],r["reason"]) for r in rows if not number(r,"complete"))
            reasons.extend(dict(group=group,policy=k,stage=a,reason=b,n=v) for (a,b),v in counts.items())
            for partner in wins:
                if partner!=k:
                    paired.append(dict(group=group,baseline=k,policy=partner,n=len(rows),
                                       **transition(wins[k],wins[partner])))
            if k in MIX:
                for a,count in Counter(r.get("choice") or "before_choice" for r in rows).items():
                    choices.append(dict(group=group,policy=k,choice=a,n=count))
    write(OUT/"metrics.csv",result)
    write(OUT/"transitions.csv",paired)
    write(OUT/"conditional.csv",stages)
    write(OUT/"failures.csv",reasons)
    if choices:
        write(OUT/"selection.csv",choices)
    (OUT/"union.json").write_text(json.dumps(unions,indent=2)+"\n")
    return result


def plot(cases,metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = ["#c66241","#177562"]
    ws = winners(cases)
    keys = [k for k in (*BASE,*RESIDUAL,*MIX,*ADDITIONAL) if k in ws]
    names = [LABELS.get(k,k) for k in keys]
    fig,axes = plt.subplots(1,2,figsize=(12,3+len(keys)*.4),layout="constrained",
                           gridspec_kw={"width_ratios":[1.5,1]})
    x = np.arange(len(keys))
    table = {(r["group"],r["policy"]):r for r in metrics}
    arr = np.array([[table[g,k]["complete"] for g in GROUPS] for k in keys])
    axes[0].imshow(arr,cmap="BuGn",vmin=0,vmax=30,aspect="auto")
    for (i,j),a in np.ndenumerate(arr):
        axes[0].text(j,i,str(a),ha="center",va="center",color="white" if a>19 else "#172238")
    axes[0].set(yticks=x,yticklabels=names,xticks=range(4),xticklabels=GROUPS,
                title="Complete episodes by distribution  /  30")
    for i,k in enumerate(keys):
        r = table["all",k]
        axes[1].plot([r["lo95"],r["hi95"]],[i,i],color="#3c8077",lw=2)
        axes[1].plot(r["complete"]/120,i,"o",color="#163842")
        axes[1].text(r["hi95"]+.01,i,f"{r['complete']}/120",va="center")
    axes[1].set(yticks=[],ylim=(len(keys)-.5,-.5),xlim=(0,.65),title="All episodes  /  Wilson 95% CI")
    fig.savefig(FIG/"success.png",dpi=160)
    plt.close(fig)
    fig,axs = plt.subplots(len(keys),2,figsize=(10,2.45*len(keys)),layout="constrained")
    for i,k in enumerate(keys):
        for j,b in enumerate(("cube","dest")):
            ax = axs[i,j]
            data = [(v[k],s in ws[k]) for s,v in cases.items() if v[k]["group"] in
                    (("cube","both") if not j else ("bin","both"))]
            xx,yy = [np.array([float(r[b+"_"+coord])*1000 for r,w in data]) for coord in "xy"]
            count,edges,ys = np.histogram2d(xx,yy,bins=(8,6),range=((0,300),(-300,300)))
            ok = np.histogram2d(xx,yy,bins=(edges,ys),weights=[int(w) for r,w in data])[0]
            mat = np.divide(ok,count,out=np.full_like(ok,np.nan),where=count>0)
            ax.pcolormesh(edges,ys,mat.T,cmap="YlGnBu",vmin=0,vmax=1)
            ax.scatter(xx,yy,s=14,c=[colors[int(w)] for r,w in data],linewidths=.4,edgecolor="white")
            ax.set_title(names[i]+"    "+b+" XY (mm)  "+str(int(ok.sum()))+"/60")
    fig.suptitle("Completion rate within XY cells  |  white = no trials  |  teal pass, orange stop")
    fig.savefig(FIG/"workspace.png",dpi=140)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(12,1.9+len(keys)*.45),layout="constrained")
    ax.imshow([[int(s in ws[k]) for s in sorted(cases)] for k in keys],aspect="auto",
              cmap=ListedColormap(["#e5c8bd","#167261"]),vmin=0,vmax=1)
    for n in (29.5,59.5,89.5):
        ax.axvline(n,color="white",lw=3)
    ax.set(yticks=x,yticklabels=names,xticks=[14.5,44.5,74.5,104.5],xticklabels=GROUPS,
           title="Paired episodes in seed order  |  green = complete including HOME")
    fig.savefig(FIG/"paired.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    records = read_all()
    write(OUT/"independence.csv",overlap(records))
    metrics = analyze(records)
    plot(records,metrics)
    print([(r["policy"],r["complete"]) for r in metrics if r["group"]=="all"])
