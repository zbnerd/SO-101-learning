"""Analyze sealed CPU rollouts in groups, including refusals, independent of actor training."""
from collections import Counter, defaultdict
import json
from math import comb
from statistics import mean

import numpy as np
from phase09_range_report import failure, split, flag, seen, measurements, CHECKS, GAUGES
from phase10_archive import ROOT, OBS, OUT, FIG, read, save, load
from phase10_baseline import read_audit
from phase10_report import BLUE, GREEN, ORANGE, plt, done, ci
from phase10_reward import trace

# A..I refer to the indicated physical run, not to a chosen counterfactual.
LABEL = dict(A="FSM",D="Fusion",E="Forecast",F="ACT",B="BC",I="Diffusion",
             H="History BC",G="Residual BC",T="Transfer",O="Rule",P="PPO",
             Q="PPO + rescan",K="+ ranking",J="PPO + ACT",L="PPO + Diff.",R="Res. PPO")
GROUPS = ("narrow","cube","bin","both")
TEST = {3411000+i*1000+j:g for i,g in enumerate(GROUPS) for j in range(30)}
HIST = (11,23,37,53,71,3141017,3144002,3144026)
EXTRA = (3172023,3174000)
EARLY = ("selected","plan","bilateral","hold","transfer","placed","complete","strict_complete")


def splits(tracks):
    attempts = [d["meta"] for d in tracks.values()]
    test,regression = [],[]
    for r in attempts:
        s = int(r["seed"])
        if s in TEST:
            assert TEST[s]==r["group"]
            test.append(r)
        else:
            regression.append(r)
    groups = split(test,("seed",))
    assert len(groups)==120 and len({r["scene"] for r in test})==120
    assert len({r["initial"] for r in test})==120
    methods = {r["policy"] for r in test}
    expected = set()
    for file in OUT.glob("*_freeze.json"):
        freeze = json.loads(file.read_text())
        if freeze["job"]!="attribution":
            expected.update(freeze["eligible"])
    assert methods==expected
    paired = []
    for (s,),batch in groups:
        assert len(batch)==len(methods)==len({r["policy"] for r in batch})
        assert len({(r["scene"],r["initial"]) for r in batch})==1
        for members in ("EFBITGHR","EFBIT","POQKJL","PJL","QK"):
            rows = [r for r in batch if r["policy"] in members]
            if len(rows)<2:
                continue
            for name in ("lower_state","lower_prefix","close_state","close_prefix"):
                values = {r[name] for r in rows if r.get(name)}
                paired.append(dict(seed=s,members=members,feature=name,distinct=len(values),
                              reached=sum(bool(r.get(name)) for r in rows)))
                if members in ("PJL","QK","EFBIT") or (members=="EFBITGHR" and name.startswith("lower")):
                    assert len(values)<=1,(s,members,name)
    save(OUT/"handoffs.csv",paired)
    # Reject both seed overlap and duplicate measured scenes, even if renamed.
    checks = []
    paths = list((ROOT/"results").glob("phase09-*/trials.csv"))
    paths.extend([OBS/"options.csv",*(OUT.glob("*_dev_trials.csv")),*(OUT.glob("*_routing_trials.csv"))])
    for folder in ("phase10-residual-v1","phase09-payload-v1","phase09-adapt-v1","phase09-fleet-v1"):
        paths.extend((ROOT/"results"/folder).glob("*.csv"))
    for path in sorted(set(paths)):
        with path.open() as f:
            header = f.readline().strip().split(",")
        if not {"seed","scene","initial"}&set(header):
            continue
        rows = read(path)
        if not rows:
            continue
        item = {"table":str(path.relative_to(ROOT)),"rows":len(rows)}
        for key in ("seed","scene","initial"):
            values = {r[key] for r in rows if r.get(key)}
            if key!="seed":
                values = {v for v in values if len(v)==64}
            item[key] = len(values)
            overlap = values&{r[key] for r in test}
            assert not overlap,(item,key,overlap)
        checks.append(item)
    save(OUT/"overlap.csv",checks)
    return test,regression,[k for k in LABEL if k in methods]


def rate_table(rows):
    rates,stats,failures,overview = [],[],[],[]
    checks = {**CHECKS,"supervisor_stop":None,"recover":"retried","recontacts_any":None,
              "off_target":None,"reached_policy":None,"held_given_policy":"reached_policy",
              "complete_given_policy":"reached_policy","seen":None,"trial_hazard":None}
    checks.pop("home_pose")
    for r in rows:
        r["retried"] = int(flag(r,"retries")>0)
        r["recover"] = flag(r,"complete")*r["retried"]
        r["safe_stop"] = int(r["stop"]=="SAFE_STOP")
        r["supervisor_stop"] = int(r["reason"] in ("horizon","command_range","joint_limit","motion_limit",
                                "state_timeout","stale","command_order","contact_loss","excessive_force"))
        r["trial_hazard"] = int(r["outcome"]=="hazard")
        r["recontacts_any"] = int(bool(flag(r,"recontacts")))
        k = r["policy"]
        r["reached_policy"] = int(bool(r.get("lower_state")) if k in "GHR" else
            bool(r.get("close_state")) if k in "FBITJL" else bool(r.get("action")) if k in "PQK" else 0)
        r["held_given_policy"] = r["reached_policy"]*flag(r,"hold")
        r["complete_given_policy"] = r["reached_policy"]*flag(r,"complete")
        r["category"] = failure(r)
    for (method,),population in split(rows,("policy",)):
        for group in ("all","wide",*GROUPS,"round_bin","square_bin"):
            cell = [r for r in population if group=="all" or group in (r["group"],r["shape"])
                    or group=="wide" and r["group"]!="narrow"]
            if not cell:
                continue
            common = dict(policy=method,group=group)
            totals = {k:sum(flag(r,k) for r in cell) for k in checks}
            overview.append(dict(**common,n=len(cell),**totals,
                            **{k:mean(float(r[k]) for r in cell) for k in ("reward","duration","elapsed")}))
            for name,condition in checks.items():
                rates.append(dict(**common,metric=name,scope="all",**ci(totals[name],len(cell))))
                if condition:
                    subset = [r for r in cell if seen(r,condition)]
                    rates.append(dict(**common,metric=name,scope=condition,
                                   **ci(sum(flag(r,name) for r in subset),len(subset))))
            for name in (*GAUGES,"inference_ms","reward","residual_cost","learned","min_mm"):
                vals = [r[name] for r in cell if r.get(name) and (name!="peak_pad_n" or flag(r,"issued"))]
                stats.append(dict(**common,metric=name,**measurements(vals)))
            for (kind,state,reason),v in split(cell,("category","failure","reason")):
                if kind!="complete":
                    failures.append(dict(**common,category=kind,state=state,reason=reason,n=len(v),
                                         seeds=" ".join(r["seed"] for r in v)))
    for name,data in (("rates",rates),("gauges",stats),("failures",failures),("summary",overview)):
        save(OUT/(name+".csv"),data)
    return [r for r in overview if r["group"]=="all"]


def contrasts(rows,methods):
    changes = []
    for a in methods:
        for b in methods:
            if a==b:
                continue
            for group in ("all","wide",*GROUPS):
                sel = [r for r in rows if group=="all" or r["group"]==group
                       or (group=="wide" and r["group"]!="narrow")]
                for field in ("complete","strict_complete","selected","hold","placed"):
                    p,q = ({r["seed"] for r in sel if r["policy"]==k and flag(r,field)} for k in (a,b))
                    n = len(sel)//len(methods)
                    win,loss = len(q-p),len(p-q)
                    m = win+loss
                    sig = min(1.,2*sum(comb(m,i) for i in range(min(win,loss)+1))/2**m)
                    changes.append(dict(group=group,metric=field,base=a,candidate=b,n=n,
                        both=len(p&q),gain=win,loss=loss,neither=n-len(p|q),delta_pp=100*(win-loss)/n,
                        p_exact=sig,gained=" ".join(sorted(q-p)),lost=" ".join(sorted(p-q))))
    save(OUT/"pairs.csv",changes)


def regression(rows):
    prior = read_audit()
    subset = set(prior["failed"])
    old = read(ROOT/"results/phase09-payload-v1/trials.csv")
    lookup = {(int(r["seed"]),r["policy"]):r for r in old}
    trials = []
    for s in sorted(subset|set(HIST)|set(EXTRA)):
        sample = [r for r in rows if int(r["seed"])==s]
        assert len({(r["initial"],r["scene"]) for r in sample})==1
        ref = lookup[s,"A"]
        for r in sample:
            assert ref["initial"]==r["initial"] and ref["scene"]==r["scene"]
            if (s,r["policy"]) in lookup:
                assert lookup[s,r["policy"]]["sha256"]==r["sha256"]
        trials.append(dict(seed=s,group=ref["group"],failed_all=int(s in subset),
            previous=" ".join(k for k in "ABCDEFG" if int(lookup[s,k]["complete"])),
            held_before=int(s in prior["held"]),early=int(s in prior["early"]),
            observation=int(s in prior["scene_failure"]),
            **{r["policy"]:("ok" if int(r["complete"]) else r["failure"]+"/"+r["reason"]) for r in sample}))
    save(OUT/"regression.csv",trials)
    report = []
    for (method,),batch in split(rows,("policy",)):
        for name,ids in (("missed",subset),("early",prior["early"]),("observation",prior["scene_failure"]),
                         ("held",prior["held"]),("historical",HIST)):
            sel = [r for r in batch if int(r["seed"]) in ids]
            if not sel:
                continue
            assert len(sel)==len(ids)
            for k in EARLY:
                good = [r["seed"] for r in sel if flag(r,k)]
                report.append(dict(set=name,policy=method,stage=k,**ci(len(good),len(sel)),seeds=" ".join(good)))
    save(OUT/"recovery.csv",report)
    return [r for r in report if r["set"]=="missed" and r["stage"]=="complete"]


def cost_sensitivity(tracks):
    # Recorded q samples @30 Hz. Finite differences are not instantaneous servo peaks.
    items = []
    plans = Counter()
    for f in OUT.glob("*_plans.csv"):
        if any(word in f.name for word in ("dev","midpoint")):
            continue
        for row in read(f):
            if row["method"] in {"A","B","C","D","R192","forecast"}:
                plans[row["track"]] += 1
    for (group,s,k),d in tracks.items():
        r = d["meta"]
        if s not in TEST:
            continue
        hist = trace(r)
        assert abs(sum(x["progress"] for x in hist))<1e-7
        ok = r["outcome"] in ("strict","success")
        terminal = hist[-1]["terminal"]
        base = float(r["reward"])
        if ok:
            assert abs(base-terminal+int(r["steps"])/9000+float(r.get("residual_cost") or 0))<1e-6
        else:
            assert base==terminal
        def peak(x):
            return float(np.max(abs(x),initial=0))
        v = np.diff(d["q"],axis=0)*30
        a = np.diff(v,axis=0)*30
        jerk = np.diff(a,axis=0)*30
        proxy = np.linalg.norm(v,axis=1)
        costs = dict(distance=proxy.sum()/30/20,speed=peak(v)/4,acceleration=peak(a)/120,
                     jerk=peak(jerk)/4000,force=float(r["peak_pad_n"] or 0)/12,
                     energy=float(proxy@proxy)/30/50,
                     reobserve=(flag(r,"moves")+bool(r.get("rescan")))/2,
                     replan=max(0,plans[r["track"]]-1)/3)
        items.append(dict(seed=s,policy=k,status=r["outcome"],terminal=terminal,
                          reward=base,progress=sum(x["progress"] for x in hist),
                          transport_proposals=plans[r["track"]],seconds_cost=hist[-1]["costs"].get("time",0),
                          residual_cost=hist[-1]["costs"].get("residual",0),
                          **{name:float(np.clip(value,0,1)) if ok else 0 for name,value in costs.items()}))
    save(OUT/"receipts.csv",items)
    result = []
    for (k,),rows in split(items,("policy",)):
        for cost in costs:
            result.append(dict(policy=k,name=cost,n=len(rows),mean_before=mean(r["reward"] for r in rows),
                               mean_after=mean(r["reward"]-r[cost] for r in rows),
                               mean_penalty=mean(r[cost] for r in rows)))
    save(OUT/"cost_sensitivity.csv",result)


def draw(rows,summary,methods):
    table = {r["policy"]:r for r in summary}
    entries = [table[k] for k in methods]
    names = [LABEL[k] for k in methods]
    colors = [GREEN if k in "OPQK" else ORANGE if k in "RJLT" else BLUE for k in methods]
    fig,axes = plt.subplots(1,2,figsize=(12,6),sharey=True)
    for ax,metric,title in zip(axes,("complete","strict_complete"),("Placement + HOME","Strict")):
        for j,r in enumerate(entries):
            bounds = ci(r[metric],120)
            ax.barh(j,r[metric]/120,color=colors[j])
            ax.plot([bounds["low"],bounds["high"]],[j,j],lw=1.7,color="#182d40")
            ax.text(.51,j,str(r[metric]),ha="right",va="center")
        ax.set(yticks=range(len(methods)),yticklabels=names,title=title,xlim=(0,.53))
    axes[0].invert_yaxis()
    done(fig,FIG/"success.png","New scenes  /  120 per policy, Wilson 95% intervals, raw counts at right")
    fig,axes = plt.subplots(1,2,figsize=(13,6),sharey=True)
    for ax,keys,columns,title in (
        (axes[0],EARLY,["ID","Path","Grip","Hold","Carry","Placed","Home","Strict"],"Stages reached"),
        (axes[1],GROUPS,["Narrow","Cube","Bin","Both"],"Placement + HOME per group")):
        matrix = np.array([[r[k] if k in EARLY else sum(flag(x,"complete") for x in rows
                   if x["group"]==k and x["policy"]==r["policy"]) for k in keys] for r in entries])
        den = 120 if keys==EARLY else 30
        ax.imshow(matrix,vmin=0,vmax=den,cmap="Blues",aspect="auto")
        ax.grid(False)
        ax.set(yticks=range(len(names)),yticklabels=names,xticks=range(len(keys)),
               xticklabels=columns,title=f"{title} / {den}")
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>.58*den else "#132e45")
    done(fig,FIG/"stages.png","Paired evaluation  /  no resampling after refusal")
    hist = sorted({r["category"] for r in rows if not flag(r,"complete")})
    fig,ax = plt.subplots(figsize=(11,6))
    left = np.zeros(len(names))
    for j,name in enumerate(hist):
        x = [sum(r["category"]==name and r["policy"]==k for r in rows) for k in methods]
        ax.barh(names,x,left=left,label=name,color=plt.cm.tab20(j*2%20+j//10))
        left += x
    ax.invert_yaxis()
    ax.legend(bbox_to_anchor=(1.01,1),loc="upper left",frameon=False)
    ax.set_xlabel("Unfinished trials (out of 120)")
    done(fig,FIG/"failures.png","Failure stage  /  first unresolved cause retained")
    fig,ax = plt.subplots(figsize=(10,5.8))
    for j,r in enumerate(entries):
        ax.barh(j,r["reward"],color=colors[j])
        ax.text(r["reward"]+.3,j,f"{r['reward']:.2f}     ({r['complete']} HOME)",va="center")
    ax.set(yticks=range(len(names)),yticklabels=names,
           xlim=(min(-1,min(r["reward"] for r in entries)-1),max(r["reward"] for r in entries)+12))
    ax.invert_yaxis()
    done(fig,FIG/"returns.png","Mean full-task return  /  post-hoc, independent of training reward")
    selected = [k for k in "ADPKR" if k in methods]
    fig,axes = plt.subplots(2,len(selected),figsize=(3.3*len(selected),6.2),squeeze=False,sharex=True,sharey=True)
    for col,k in enumerate(selected):
        for ax,prefix,g in zip(axes[:,col],("cube","dest"),("cube","bin")):
            v = [r for r in rows if r["policy"]==k and r["group"] in (g,"both")]
            xy = np.array([[float(r[prefix+"_x"]),float(r[prefix+"_y"])] for r in v])*1000
            num,xe,ye = np.histogram2d(*xy.T,bins=(6,9),range=((0,300),(-270,270)))
            good = np.histogram2d(*xy.T,bins=(xe,ye),weights=[flag(r,"complete") for r in v])[0]
            rates = np.divide(good,num,out=np.full_like(good,np.nan),where=num!=0)
            ax.pcolormesh(xe,ye,rates.T,cmap="YlGnBu",vmin=0,vmax=1)
            ax.set(title=LABEL[k]+" / "+g,xlabel="X mm")
            if col==0:
                ax.set_ylabel("Y mm")
            for i,j in zip(*np.nonzero(num)):
                ax.text(xe[i]+25,ye[j]+30,f"{int(good[i,j])}/{int(num[i,j])}",fontsize=7,
                        color="white" if rates[i,j]>.55 else "black",ha="center",va="center")
            ax.grid(False)
    done(fig,FIG/"workspace.png","Placement + HOME by randomized position  /  white cells untested")


if __name__=="__main__":
    data = load()
    test,old,methods = splits(data)
    results = rate_table(test)
    contrasts(test,methods)
    cost_sensitivity(data)
    draw(test,results,methods)
    import phase10_diagnostics as diagnostics
    diagnostics.midpoint()
    diagnostics.attribute(test,old)
    diagnostics.paired_changes()
    diagnostics.penalties()
    diagnostics.transport_pairs(data)
    info = dict(methods=methods,episodes=len(test),regressions=len(old),
                previously_failed=regression(old),
                any_complete=len({r["seed"] for r in test if int(r["complete"])}))
    (OUT/"overview.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)
