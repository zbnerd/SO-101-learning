"""Preflight-only protocol and statistics, never merge these rows with execution."""
from collections import Counter
import json
import sys
from phase09_gates_analysis import OUT,FIG,load,save,write,plot,plt
from phase09_gates_protocol import digest,R
from phase09_gates_results import wilson
from scipy.stats import binomtest
import numpy as np


def rows(job):
    raw=load(job+"/queries")
    seeds={r["seed"] for r in raw}
    assert all(int(r["executed"])==0 for r in raw)
    assert len(seeds)==(110 if job=="holdout" else 16)
    if job=="holdout":
        spec=json.loads((OUT/"planning.json").read_text())
        assert sorted(map(int,seeds))==spec["seeds"]
        assert len({r["scene"] for r in raw})==110
        assert {r["scene"] for r in raw}.isdisjoint({r["scene"] for r in load("calibrated/queries")})
    return raw


def freeze():
    pilot=rows("calibrated")
    path=OUT/"planning.json"
    if path.exists():
        raise FileExistsError(path)
    inventory=json.loads((OUT/"calibrated/inventory.json").read_text())
    assert len(inventory["episodes"])==16
    worst=110*max(int(x["size"]) for x in load("calibrated/sizes"))
    assert worst<10**10
    seed=[3970000+i*100+j for i in range(11) for j in range(10)]
    assert set(seed).isdisjoint(int(r["seed"]) for r in load("seeds")+load("calibrated/queries"))
    assert all(any(r["kind"]==source and r["level"]=="0" and r["plan_found"]=="1"
                   and r["algorithm"]=="P4" and r["mode"]=="F" for r in pilot) for source in ("sensor","oracle"))
    modules=["gates_graph","tamp","tamp_graph","gates_axes","gates_entry","expert","expert_storage"]
    save(path,dict(source={f"phase09_{m}.py":digest(R/f"phase09_{m}.py") for m in modules},seeds=seed,
              scope="geometry only, no command authority",levels=11,per_level=10,budget=16,primary="P4 F cost B4",
              comparisons=["P0","P1","P2","P3","P4","P6"],pilot_max_projection_bytes=worst,
              pilot=digest(OUT/"calibrated/queries.csv")))


def matched(job,normal):
    """Compare availability of proposals under the same 16-expansion budget."""
    by_seed={}
    for r in normal:
        if r["algorithm"]!="P4" or r["order"]!="cost" or r["buffer"]!="B4":
            continue
        key=r["kind"]+"_"+r["mode"]
        obj=by_seed.setdefault(int(r["seed"]),dict(seed=int(r["seed"]),scene=r["scene"],level=r["level"]))
        assert obj["scene"]==r["scene"] and key not in obj
        obj[key]=int(r["plan_found"])
        obj[key+"_outcome"]=r["status"]
        obj[key+"_order"]=r["order_found"]
    by_seed=[by_seed[k] for k in sorted(by_seed)]
    write(OUT/job/"availability.csv",by_seed)
    pairs=[]
    comparisons=[(kind+"_"+a,kind+"_"+b) for kind in ("sensor","oracle")
                 for a,b in ("AB","BC","CD","CE","CF","DF","EF","AF")]
    comparisons.extend(("sensor_"+m,"oracle_"+m) for m in "ABCDEF")
    for a,b in comparisons:
        win=[r["seed"] for r in by_seed if r[b]>r[a]]
        loss=[r["seed"] for r in by_seed if r[b]<r[a]]
        n=len(by_seed)
        flip=len(win)+len(loss)
        pairs.append(dict(baseline=a,variant=b,n=n,baseline_plans=sum(r[a] for r in by_seed),
                          variant_plans=sum(r[b] for r in by_seed),gain=len(win),loss=len(loss),
                          difference_pp=100*(len(win)-len(loss))/n,
                          paired_p=binomtest(len(win),flip).pvalue if flip else None,
                          added_seeds="|".join(map(str,win)),lost_seeds="|".join(map(str,loss))))
    write(OUT/job/"matched_plans.csv",pairs)
    if job=="holdout":
        labels=json.loads((OUT/job/"runtime.json").read_text())["levels"]
        scenarios=[(i,[r for r in by_seed if int(r["level"])==i]) for i in range(11)]
        assert len(labels)==11 and all(len(cases)==10 for i,cases in scenarios)
        fig,axes=plt.subplots(1,2,figsize=(9.5,6.1),sharey=True,layout="constrained")
        for a,kind in zip(axes,("sensor","oracle")):
            counts=np.array([[sum(r[kind+"_"+mode] for r in cases) for mode in "ABCDEF"] for _,cases in scenarios])
            a.imshow(counts,cmap="GnBu",vmin=0,vmax=10,aspect="auto")
            for (i,j),v in np.ndenumerate(counts):
                a.text(j,i,str(v),ha="center",va="center",color="white" if v>=7 else "#162e3c")
            a.set_yticks(range(11),[f"L{i}   {x.replace('_',' ')}" for i,x in enumerate(labels)])
            a.set_xticks(range(6),list("ABCDEF"))
            a.tick_params(length=0,pad=7)
            a.set_title("Sensor" if kind=="sensor" else "Oracle diagnostic",loc="left",pad=14)
            for spine in a.spines.values():
                spine.set_visible(False)
        fig.suptitle("9t   |   Plans found per 10 layouts at each level",size=15,weight="bold")
        fig.supxlabel("P4 search variants    ·    Geometry only    ·    No physical execution",fontsize=10)
        fig.savefig(FIG/"scenario_plans.png",dpi=150)
        plt.close(fig)


def describe(job):
    records=rows(job)
    summary=[]
    normal=[r for r in records if int(r["level"])>=0]
    if job in ("calibrated","holdout"):
        matched(job,normal)
    legacy=[r for r in records if int(r["level"])<0]
    for k in ("sensor","oracle"):
        for scope,subset in [("all",normal),("legacy",legacy)]+[(str(i),[r for r in normal if int(r["level"])==i]) for i in range(11)]:
            if not subset:
                continue
            ref={r["seed"] for r in subset if r["kind"]==k and r["algorithm"]=="P0" and r["plan_found"]=="1"}
            methods=sorted({(r["algorithm"],r["mode"],r["order"],r["buffer"]) for r in subset})
            for alg,m,order,b in methods:
                sample=[r for r in subset if (r["kind"],r["algorithm"],r["mode"],r["order"],r["buffer"])==(k,alg,m,order,b)]
                n=len(sample)
                assert n==len({r["seed"] for r in subset})
                win={r["seed"] for r in sample if r["plan_found"]=="1"}
                low,high=wilson(n,len(win))
                times=[float(r["ms"]) for r in sample]
                moves=[r["order_found"] for r in sample if r["plan_found"]=="1"]
                summary.append(dict(kind=k,level=scope,algorithm=alg,mode=m,order=order,buffer=b,n=n,
                    proposals=len(win),lo95=low,hi95=high,additional=len(win-ref),lost=len(ref-win),
                    move=sum("relocate" in s for s in moves),regrasp=sum("regrasp" in s for s in moves),
                    expansions=sum(int(r["expanded"]) for r in sample),ik=sum(int(r["ik"]) for r in sample),
                    budget=sum(r["status"]=="budget" for r in sample),median_ms=float(np.median(times)),
                    p95_ms=float(np.percentile(times,95)),peak_kib=max(int(r["rss_kib"]) for r in sample)))
    write(OUT/job/"summary.csv",summary)
    primary=[r for r in summary if r["algorithm"]=="P4" and r["order"]=="cost" and r["buffer"]=="B4" and r["level"]=="all"]
    print(job,[(r["kind"],r["mode"],r["proposals"],r["move"],r["regrasp"]) for r in primary])
    plot(job,"9t  |  Forecast only, no physical dispatch",[r["kind"]+" / "+r["mode"] for r in primary],
         [r["proposals"] for r in primary],primary[0]["n"]+2,"Scenes with a candidate plan")


if __name__=="__main__":
    for action in sys.argv[1:]:
        freeze() if action=="freeze" else describe(action)
