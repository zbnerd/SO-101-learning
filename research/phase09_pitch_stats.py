"""Analyze exported CSV only. Matched, full-denominator analysis with explicit missing data."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import numpy as np
from scipy.stats import binomtest
from phase09_pitch_cpu import OLD,OUT,read,write,load,save
from phase09_pair_protocol import JOBS
from phase09_pitch_freeze import unsafe
from phase09_gates_results import wilson


def flag(x,k="complete"):
    return int(x.get(k) or 0)


def exact(gain,loss):
    return binomtest(gain,gain+loss).pvalue if gain+loss else 1.


def matched(pool,a,b,metric="complete"):
    counts=Counter((flag(pair[a],metric),flag(pair[b],metric)) for pair in pool.values())
    g,l=counts[0,1],counts[1,0]
    return dict(reference=a,candidate=b,metric=metric,n=len(pool),retained=counts[1,1],gain=g,loss=l,
                neither=counts[0,0],difference_pp=100*(g-l)/len(pool),mcnemar_exact=exact(g,l),
                added="|".join(str(s) for s,r in pool.items() if flag(r[b],metric)>flag(r[a],metric)),
                lost="|".join(str(s) for s,r in pool.items() if flag(r[b],metric)<flag(r[a],metric)))


def cause(x):
    if flag(x):
        return "complete"
    r=x["reason"]
    if r=="horizon":
        return "30s"
    if r=="state_timeout":
        return "watchdog"
    if r.startswith(("bin_","blind_","look_","calibration","unknown_height")):
        return "perception"
    if r.startswith(("target_","anchor_","view_")):
        return "target"
    if r.startswith(("approach_tamp","approach_transfer")):
        return "lookahead"
    if r=="approach_ik":
        return "approach IK"
    if r=="plan_budget":
        return "planning budget"
    if r.startswith("approach_"):
        return "approach path"
    if r.startswith("lower_") or x["failure"]=="DESCEND":
        return "descent"
    if r.startswith("lift_"):
        return "lift IK" if "ik" in r else "lift"
    return x["failure"] or r


def pool_rows(rows,labels):
    pool=defaultdict(dict)
    for x in rows:
        group=pool[int(x["seed"])]
        assert x["policy"] not in group
        group[x["policy"]]=x
    for group in pool.values():
        assert set(group)==set(labels)
        for k in ("group","initial","scene","shape","split"):
            assert len({x[k] for x in group.values()})==1
    assert len({x[labels[0]]["initial"] for x in pool.values()})==len(pool)
    return dict(sorted(pool.items()))


def grouping(pool,labels):
    for group in (*JOBS,"all"):
        subset={s:v for s,v in pool.items() if group=="all" or v[labels[0]]["group"]==group}
        if subset:
            yield group,subset


def summarize(rows,labels,path):
    pool=pool_rows(rows,labels)
    summary,changes,interaction,failures=[],[],[],[]
    for group,subset in grouping(pool,labels):
        n=len(subset)
        for k in labels:
            samples=[v[k] for v in subset.values()]
            data=dict(group=group,policy=k,n=n)
            for name in ("first_bin","detected","select_ok","selected","ik","plan","down","bilateral","gate",
                         "lift","hold","transfer","placed","physical","verified","home","complete","strict_complete",
                         "collision","unexpected","wrong","drop","recontact","first"):
                data[name]=sum(flag(x,name) for x in samples)
            data["initial_clear"]=sum(x["top"]=="clear" for x in samples)
            data["looks"]=sum(flag(x,"look_count")>0 for x in samples)
            data["overload"]=sum(x["reason"]=="overload" for x in samples)
            data["risk"]=sum(unsafe(x) for x in samples)
            for name in ("xy_mm","margin_rad","peak_pad_n","grip_drift_mm","prelift_push_mm","duration",
                         "elapsed","search_s","calls","solver_s","nodes","options","inference_ms","session_s"):
                vals=[float(x[name]) for x in samples if x.get(name) and np.isfinite(float(x[name]))]
                data["mean_"+name]=float(np.mean(vals)) if vals else None
                data["n_"+name]=len(vals)
            ok=data["complete"]
            den=data["select_ok"]
            data.update(rate=ok/n,conditional=ok/den if den else None)
            data["low95"],data["high95"]=wilson(n,ok)
            data["cond_low"],data["cond_high"]=wilson(den,ok) if den else (None,None)
            summary.append(data)
            for (stage,code),count in Counter((cause(x),x["reason"]) for x in samples if not flag(x)).items():
                failures.append(dict(group=group,policy=k,stage=stage,reason=code,count=count))
        for a,b in combinations(labels,2):
            for metric in ("complete","strict_complete","select_ok"):
                changes.append(dict(group=group,**matched(subset,a,b,metric)))
        if set("ACGH")<=set(labels):
            q=np.array([[flag(v[k]) for k in "ACGH"] for v in subset.values()])
            a,c,g,h=q.T
            for name,delta in {"pitch":c-a,"perception":g-a,"joint":h-a,"interaction":h-g-c+a}.items():
                # Paired cluster bootstrap. Each resample retains all four arms of a scene.
                draws=np.random.default_rng(803).choice(delta,size=(10000,n)).mean(1)
                lo,hi=np.quantile(draws,[.025,.975])
                interaction.append(dict(group=group,effect=name,n=n,pp=100*delta.mean(),low=100*lo,high=100*hi))
    write(path/"summary.csv",summary)
    write(path/"pairs.csv",changes)
    write(path/"interaction.csv",interaction)
    write(path/"failures.csv",failures)
    matrix=[]
    for s,v in pool.items():
        a=v["A"]
        matrix.append(dict(seed=s,group=a["group"],shape=a["shape"],initial=a["initial"],scene=a["scene"],
             winners="".join(k for k in labels if flag(v[k])),
             **{k:"complete" if flag(v[k]) else v[k]["reason"] or v[k]["failure"] for k in labels}))
    write(path/"matrix.csv",matrix)
    save(path/"statistics.json",dict(controllers=labels,scenes=len(pool),trials=len(rows),
          any_complete=sum(bool(x["winners"]) for x in matrix),overall=[r for r in summary if r["group"]=="all"]))
    return matrix


def attribution():
    seeds={r["seed"]:r for r in read(OLD/"pixels/audit.csv") if r["original"]=="target_scene"}
    rows=read(OLD/"pixels/objects.csv")
    combinations_found=[]
    for seed,r in seeds.items():
        obs=[x for x in rows if x["seed"]==seed and x["view"]=="0" and x["frame"]=="2"]
        cube,=[o for o in obs if o["truth"]=="block"]
        bad=set(r["reject"].split("|"))
        for n in (1,2,3):
            for exclude in combinations(["occluded","identity","orphan","track","uncertain"],n):
                combinations_found.append(dict(seed=seed,cube=cube["name"],p=cube["p"],flags=r["reject"],
                  omit="|".join(exclude),residual="|".join(sorted(bad-set(exclude))),sufficient=int(not bad-set(exclude)),
                  minimal=int(bad==set(exclude)),dispatch=0))
    write(OUT/"overlap.csv",combinations_found)
    print("23 first frames",Counter(r["reject"] for r in seeds.values()))


def sensing():
    base=OUT/"sensing"
    plans=read(base/"plans.csv")
    old={(r["seed"],r["kind"]):flag(r,"plan_found") for r in read(OLD/"holdout/queries.csv")
         if r["algorithm"]=="P4" and r["mode"]=="F"}
    table=defaultdict(dict)
    for r in plans:
        k=int(r["mode"])
        if k in (0,6):
            assert old[r["seed"],"oracle" if k==6 else "sensor"]==flag(r,"found"),r
        table[r["seed"]][k]=r
    assert len(table)==110 and len(plans)==880 and all(len(g)==8 for g in table.values())
    compare=[]
    for level in [*range(11),"all"]:
        batch={s:v for s,v in table.items() if level=="all" or int(v[0]["level"])==level}
        for k in range(8):
            compare.append(dict(level=level,plans=sum(flag(v[k],"found") for v in batch.values()),
                                **matched(batch,0,k,"found")))
    write(base/"contrasts.csv",compare)
    obs=read(base/"variants.csv")
    assert len(obs)==840
    totals=[]
    for k in sorted({r["method"] for r in obs}):
        group=[r for r in obs if r["method"]==k]
        errors=[float(r["xy_mm"]) for r in group if r["xy_mm"]]
        totals.append(dict(method=k,n=len(group),**{key:sum(flag(r,key) for r in group) for key in ("tp","fp","fn","removed")},
             rmse=np.sqrt(np.mean(np.square(errors))),p95=np.percentile(errors,95),
             latency=np.mean([float(r["latency_ms"]) for r in group]),bin_clear=sum(r["bin"]=="clear" for r in group)))
    write(base/"detection.csv",totals)
    gaps=read(base/"gaps.csv")
    reports=[]
    for level in [*range(11),"all"]:
        selected=[r for r in gaps if level=="all" or int(r["level"])==level]
        for mode in ("disc","aabb","obb","hull","cloud","voxel"):
            k=mode+"_mm"
            tested=[x for x in selected if x.get(k)]
            reports.append(dict(level=level,method=mode,pairs=len(selected),tested=len(tested),
                blocked=sum(float(x[k])<0 for x in tested),
                changed_to_positive=sum(flag(x,"entry") and float(x[k])>=0 for x in tested),
                changed_to_negative=sum(not flag(x,"entry") and float(x[k])<0 for x in tested),
                veto=sum(flag(x,"entry") for x in selected),dispatch=0))
    write(base/"envelopes.csv",reports)
    v=read(base/"tracks.csv")
    traces=[]
    for key in ["last","mean","ema","kalman"]:
        def stats(a):
            return dict(count=len(a),rmse_mm=np.sqrt(np.mean(np.square(a))),p95_mm=np.percentile(a,95))
        for n in (0,3):
            vals=[float(x[key]) for x in v if x.get(key) and (n==0 or int(x["hits"])==n)]
            if vals:
                traces.append(dict(method=key,subset="three" if n else "any",**stats(vals)))
    write(base/"temporal.csv",traces)
    assert len(read(base/"integrity.csv"))==98
    assert not any(flag(x,"executed") for x in [*obs,*plans])
    assert len(read(base/"negative.csv"))==13
    circles=read(base/"errors.csv")
    envelope=[]
    for level in [*range(11),"all"]:
        for role in ("block","other","all"):
            g=[x for x in circles if (level=="all" or int(x["level"])==level)
               and (role=="all" or (x["actual"]=="block")== (role=="block"))]
            if not g:
                continue
            d=np.array([float(x["circle_mm"])-float(x["nominal_mm"]) for x in g])
            envelope.append(dict(level=level,role=role,n=len(g),mean_error_mm=np.mean(d),
                  mean_original_mm=np.mean([float(x["inflation_mm"]) for x in g]),under=int((d<0).sum()),
                  origin_under=sum(float(x["inflation_mm"])<0 for x in g),minimum_mm=d.min(),
                  match_xy_mm=np.mean([float(x["xy_mm"]) for x in g]),
                  misclass=sum(x["predicted"]!=x["actual"] for x in g)))
    write(base/"radii.csv",envelope)
    save(base/"overview.json",dict(detectors=totals,planning=[x for x in compare if x["level"]=="all"],
                                  tracking=traces,spatial=[x for x in reports if x["level"]==2]))


if __name__=="__main__":
    attribution()
    if (OUT/"sensing/plans.csv").exists():
        sensing()
    dev=OUT/"development"
    if (dev/"trials.csv").exists():
        rows=read(dev/"trials.csv")
        summarize([r for r in rows if r["split"]=="validation"],load(OUT/"development.json")["labels"],dev)
        write(dev/"regression.csv",[r for r in rows if r["split"]=="regression"])
    if (OUT/"freeze.json").exists():
        spec=load(OUT/"freeze.json")
        if all((OUT/job/"trials.csv").exists() for job in spec["jobs"]):
            trials=[r for job in spec["jobs"] for r in read(OUT/job/"trials.csv")]
            assert len(trials)==120*len(spec["labels"])
            summarize(trials,spec["labels"],OUT)
