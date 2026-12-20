"""Statistics on stored Kaggle measurements only. No simulation, training or seed selection."""
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean,median
import sys
from zipfile import ZipFile
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np

from phase09_pair_report import paired
from phase09_range_report import rate
from phase09_reflex_collect import read,load,write,dump,index
from phase09_reflex_cpu import OUT,FIG,PAIR,ROOT
from phase09_reflex_protocol import SINGLE,SHARDS,JOBS

BLUE,TEAL,RED,GOLD="#2a5284","#007e71","#bd4847","#b07916"


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)


def split(rows,key):
    groups=defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def avg(rows,key):
    values=[float(r[key]) for r in rows if r.get(key) not in ("",None)]
    return mean(values) if values else None


def closed(rows):
    return sum(int(r["complete"]) for r in rows)


def noise_audit():
    raw=index(read(OUT/"contact/decisions.csv"))
    rows=read(OUT/"seeds/noise.csv")
    data=defaultdict(dict)
    for r in rows:
        y={int(k[1:]):float(v) for k,v in r.items() if v and k[0]=="j"}
        assert len(y)==50
        data[r["policy"],r["noise"]][int(r["seed"])]=y
    def corr(a,b,align):
        if not align:
            a,b=map(lambda v:list(v.values()),(a,b))
        else:
            shared=sorted(set(a)&set(b))
            a,b=[[v[j] for j in shared] for v in (a,b)]
        return float(np.corrcoef(np.diff(a),np.diff(b))[0,1])
    policies=sorted(set(r["policy"] for r in rows))
    old,new=policies
    fixed=data[new,"803"]
    maximum=max(abs(y[int(r["frame"])]-float(r["jaw_cmd"])) for s,y in fixed.items()
                for r in raw[f"narrow_{s}_{new}"])
    assert maximum<1e-5
    summary=dict(max_error_rad=maximum,aligned=corr(fixed[3700000],fixed[3700003],True),
                 local=corr(fixed[3700000],fixed[3700003],False))
    detail=[]
    for (policy,seed),sample in sorted(data.items()):
        assert len(sample)==6
        series=[r for r in rows if r["policy"]==policy and r["noise"]==seed]
        detail.append(dict(policy=policy,noise=seed,lag1=avg(series,"lag1"),mean_reopen=avg(series,"reopen"),
                           absolute=mean(corr(a,b,True) for a,b in combinations(sample.values(),2)),
                           relative=mean(corr(a,b,False) for a,b in combinations(sample.values(),2))))
    write(OUT/"seeds/correlations.csv",detail)
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for row,policy in enumerate(policies):
        group=[r for r in rows if r["policy"]==policy]
        array=[r for r in group if r["noise"].isdigit()]
        assert len(array)==180 and len(set(r["noise"] for r in array))==30
        varying=[r for r in array if r["noise"]!="803"]
        sd=[float(r["variance"])**.5 for r in read(OUT/"seeds/variation.csv") if r["policy"]==policy and r["axis"]=="5"]
        summary[policy]=dict(rng_rms=avg(varying,"rms_change"),jaw_sd=mean(sd),
            rgb_rms=avg([r for r in group if r["noise"]=="rgb"],"rms_change"),
            peak_803=[int(r["peak"]) for r in group if r["noise"]=="803"],
            peak_swap=[int(r["peak"]) for r in group if r["noise"]=="swap"],
            peak_0=[int(r["peak"]) for r in group if r["noise"]=="zero"],
            peak_hist=dict(Counter(r["peak"] for r in array)),reopen=avg(array,"reopen"),
            lag1=avg(array,"lag1"))
        ax,hist=axes[row]
        for name,color in [("803",BLUE),("804",TEAL),("zero",GOLD)]:
            y=data[policy,name][3700000]
            ax.plot(list(y.keys()),list(y.values()),label=name,color=color)
        ax.set(title=policy+" | same 50 observations",ylabel="Jaw target (rad)",xlabel="Global frame (0-based)")
        ax.legend(ncol=3,fontsize=8)
        hist.hist([int(r["peak"]) for r in array],bins=np.arange(137.5,190),color=TEAL)
        hist.set(title="Peak opening | 30 RNG draws x 6 scenes",ylabel="Count",xlabel="Global frame (0-based)")
    dump(OUT/"seeds/analysis.json",summary)
    save(fig,"noise")


def hardware():
    rows=read(OUT/"joints/runs.csv")
    assert len(rows)==4367 and sum(int(r["frames"]) for r in rows)==2465943
    totals=[]
    for group in read(ROOT/"results/phase09-multi-v1/observations.csv"):
        ids=set()
        for token in group["episode_examples"].split():
            interval=list(map(int,token.split("-")))
            ids.update(range(interval[0],interval[-1]+1))
        assert len(ids)==int(group["episode_count"])
        v=[r for r in rows if int(r["ep"]) in ids]
        totals.append(dict(candidate=group["proxy"],episodes=len(v),identity=group["identity"],
                           mean_min_rad=avg(v,"min_target"),closed_travel_rad=avg(v,"closure_rad"),
                           after_stop_rad=avg(v,"extra_rad"),mean_abs_error=avg(v,"mean_abs_error")))
    write(OUT/"joints/cooccurrence.csv",totals)
    rows=read(OUT/"plant/physics.csv")
    assert len(rows)==108
    source={(r["policy"].split("_")[0],r["seed"]):r for r in read(OUT/"contact/trials.csv")
            if r["policy"]=="fsm" or "4367" in r["policy"]}
    summary=[]
    for k,v in split(rows,"kind").items():
        ref={r["seed"]:r for r in v if r["mode"]=="native"}
        for s,r in ref.items():
            assert abs(float(r["closure_peak"])-float(source[k,s]["closure_peak"]))<1e-7
        for mode,g in split(v,"mode").items():
            assert len(g)==6 and all(int(r["n"])<=int(r["requested"]) for r in g)
            assert all(r["commands"]==ref[r["seed"]]["commands"] for r in g if r["n"]==r["requested"])
            summary.append(dict(kind=k,mode=mode,peak=avg(g,"closure_peak"),overloads=sum(
                r["reason"]=="overload" for r in g),both=sum(bool(r["first_pair"]) for r in g),
                short=sum(r["n"]!=r["requested"] for r in g),push=avg(g,"push_mm")))
    write(OUT/"plant/summary.csv",summary)
    fig,(ax,b)=plt.subplots(1,2,figsize=(10,3.6))
    joint=read(OUT/"joints/joint.csv")
    for label,v in split(joint,"group").items():
        ax.plot(np.arange(9)*1000/30,[float(r["mean"]) for r in v if r["metric"].startswith("lag_")],
                marker="o",label=label+" episodes")
    ax.set(xlabel="State sampled after target (ms)",ylabel="Absolute error (rad)",title="Real paired positions")
    ax.legend()
    for i,(label,v) in enumerate(split(summary,"kind").items()):
        b.bar(np.arange(len(v))+.25*i,[r["peak"] for r in v],width=.24,label=label)
        b.set_xticks(np.arange(len(v))+.25,[r["mode"] for r in v],rotation=20)
    b.set(title="Command-matched closure prefixes",ylabel="Mean peak pad load (N)")
    b.legend(ncol=3)
    save(fig,"plant")


def reading(job):
    return read(OUT/job/"trials.csv")


def table(rows,phase):
    recs=[]
    for policy,v in split(rows,"policy").items():
        def count(field):
            return sum(int(r.get(field) or 0) for r in v)
        n=len(v)
        a=rate(closed(v),n)
        stats={field:count(field) for field in ("gate","bilateral","lift","hold","transfer","physical",
                                               "placed","home","strict_complete","first","collision",
                                               "drop","unexpected","recontact","wrong","decisions","interventions")}
        avgs={field:avg(v,field) for field in ("duration","elapsed","closure_n","closure_peak","peak_pad_n",
                   "imbalance_n","prelift_push_mm","grip_drift_mm","tracking_rad","reopening","inference_ms",
                   "control_ms","additional_rad","speed5","accel5","jerk5")}
        recs.append(dict(phase=phase,policy=policy,**a,**stats,**avgs,
                     touch=sum(bool(r.get("first_touch")) for r in v),
                     pair=sum(bool(r.get("first_pair")) for r in v),
                     overloaded=sum(r["reason"]=="overload" for r in v),
                     intervention=count("interventions")/count("decisions") if count("decisions") else None))
    return recs


def summary(step):
    names=["contact",*SINGLE]
    if step!="single":
        names.extend(["check-"+j for j in SINGLE if (OUT/("check-"+j)/"trials.csv").exists()])
        names.append("joint")
    aggregate=[]
    failures=[]
    for name in names:
        rows=reading(name)
        aggregate.extend(table(rows,name))
        for (label,cause),count in Counter((r["policy"],r["reason"] or r["failure"] or r["stop"])
                                           for r in rows if not int(r["complete"])).items():
            failures.append(dict(phase=name,policy=label,reason=cause,n=count))
    write(OUT/"development.csv",aggregate)
    write(OUT/"failures.csv",failures)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,job in zip(axes.flat,SINGLE):
        models=[r for r in aggregate if r["phase"]==job]
        x=np.arange(len(models))
        for col,c in (("k",BLUE),("strict_complete",TEAL),("overloaded",RED)):
            ax.bar(x,[(-1 if col=="overloaded" else 1)*r[col] for r in models],
                   color=c,label={"k":"Complete (total)","strict_complete":"Strict (subset)","overloaded":"Overload (below zero)"}[col])
        ax.set_ylim(-6.5,6.5)
        ax.set_xticks(x,[r["policy"].replace("diffusion_","DP ") for r in models],rotation=61,ha="right")
        ax.set_title(dict(slow="A   First touch",drive="D   Jaw motion",chunk="C   Action chunks",random="B   Noise / steps")[job])
        ax.axhline(0,color="black",lw=.5)
    axes[0,0].legend(fontsize=9,ncol=3,loc="lower left",bbox_to_anchor=(0,1.1),frameon=False)
    save(fig,"screen")
    fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True)
    data={}
    for j in names[:5]:
        with ZipFile(FIG/j/"replay.zip") as z:
            for r in reading(j):
                if int(r["seed"])==3700000:
                    with np.load(BytesIO(z.read(r["track"]+".npz"))) as f:
                        frames=np.flatnonzero(f["state"][:-1]=="GRASP")
                        data[r["policy"]]=((f["time"][1:][frames]-f["time"][frames[0]])*1000,
                                          f["command"][frames,5],f["sensor"][frames,:2].max(1))
    for i,(k,first,second) in enumerate([("bc","bc_A3","bc_D4"),("act","act_A3","act_D9"),
                                       ("diffusion","diffusion_B4","diffusion_C7")]):
        for label,c in zip([k+"_real4367_jaw",first,second,"fsm"],[RED,BLUE,TEAL,GOLD]):
            t,u,f=data[label]
            axes[i,0].plot(t,u,label=label,color=c)
            axes[i,1].plot(t,f,color=c)
        axes[i,0].legend(ncol=2,fontsize=8)
        axes[i,0].set_ylabel(k+" target (rad)")
        axes[i,1].set_ylabel("Max of pads (N)")
        axes[i,1].axhline(12,color="grey",ls="--",lw=.8)
    for ax in axes[2]:
        ax.set_xlabel("Time from jaw handoff (ms)")
    axes[0,0].set_title("Development 3700000  |  Sent targets")
    axes[0,1].set_title("30 Hz samples + terminal alarm")
    save(fig,"commands")


def touch_detail():
    """Keep the 600 Hz interval from first contact to shutdown visible."""
    fig,axes=plt.subplots(2,2,figsize=(10,5.5),sharex=True,sharey=True)
    for col,job in enumerate(("contact","slow")):
        samples=index(read(OUT/job/"example.csv"))
        for r in reading(job):
            if r["track"] not in samples:
                continue
            x=samples[r["track"]]
            ax=axes[int(r["policy"].startswith("act")),col]
            def t(n):
                return (int(n)-int(r["first_touch"]))*1000/600
            times=[t(v["step"]) for v in x]
            for n in range(int(r["close_step"]),int(x[-1]["step"]),20):
                if -40<t(n)<350:
                    ax.axvline(t(n),color="0.9",lw=.7)
            for k,c in (("left",BLUE),("right",TEAL)):
                ax.plot(times,[float(v[k]) for v in x],color=c,label=k)
            for name,c in (("first_touch","0.4"),("first_pair",GOLD),("overload_step",RED)):
                if r.get(name):
                    ax.axvline(t(r[name]),color=c,ls="--",lw=1,label=name)
            ax.axhline(12,color=RED,lw=.6)
            ax.set(xlim=(-40,350),ylim=(-.5,13),title=r["policy"])
    for ax in axes[1]:
        ax.set_xlabel("Time from first touch (ms)")
    for ax in axes[:,0]:
        ax.set_ylabel("Pad load (N)")
    axes[0,0].legend(ncol=5,loc="lower left",bbox_to_anchor=(0,1.15),frameon=False)
    save(fig,"touch")


def random_control():
    ref=reading("contact")
    rnd=reading("random")
    extra=reading("repeat")
    c7={r["seed"]:r for r in reading("chunk") if r["policy"]=="diffusion_C7"}
    assert all(r["sha256"]==c7[r["seed"]]["sha256"] for r in extra if r["policy"]=="diffusion_C7_trace")
    rows=[]
    for seed,reference in enumerate(["diffusion_real4367_jaw","diffusion_B1","diffusion_B1b","diffusion_B1c"],803):
        for scheme,policy in [("vary",reference),("fixed","diffusion_B4"+(f"_N{seed}" if seed!=803 else ""))]:
            v=[r for r in ref+rnd+extra if r["policy"]==policy]
            assert len(v)==6
            rows.append(dict(seed=seed,scheme=scheme,**table(v,"diagnostic")[0]))
    write(OUT/"rng_control.csv",rows)


def command_audit(jobs):
    """Distinguish temporal fusion from the physical command filter and the arm supervisor."""
    summaries=[]
    for job in jobs:
        commands=index(read(OUT/job/"decisions.csv"))
        for policy,trials in split(reading(job),"policy").items():
            sent=[a for r in trials for a in commands[r["track"]][:int(r.get("decisions") or 0)]]
            if not sent:
                continue
            assert all(a["decision"]=="clear" for a in sent)
            if job!="contact":
                assert sum(int(a["applied"]) for a in sent)==sum(int(r["learned"]) for r in trials)
            def series(k):
                return np.array([float(a[k]) for a in sent])
            target=series("jaw_cmd")
            if "raw" in sent[0]:
                np.testing.assert_array_equal(series("filtered"),target)
                raw=series("raw")
            else:
                raw=target
            def rms(a):
                return float(np.mean(a**2)**.5)
            data=dict(job=job,policy=policy,frames=len(sent),finished=sum(int(a["applied"]) for a in sent),
                      grasp_scenes=sum(bool(commands[r["track"]]) for r in trials),
                      jaw_changed=int((abs(raw-target)>1e-8).sum()),jaw_delta_rad=rms(raw-target),
                      vs_reference_rad=rms(target-series("reference_cmd")))
            if "latest" in sent[0]:
                # CSV stores numpy float32 targets as shortest round-trip decimals.
                latest=series("latest").astype(np.float32).astype(float)
                change=abs(latest-raw)>1e-8
                np.testing.assert_array_equal(series("blend_change"),change)
                data.update(blended=int(change.sum()),blend_delta_rad=rms(latest-raw),
                            adjusted=int((abs(latest-target)>1e-8).sum()))
            if "control_ms" in sent[0]:
                ms=series("control_ms")
                data.update(inference_mean_ms=float(series("inference_ms").mean()),
                            control_p95_ms=float(np.percentile(ms,95)),
                            over_33ms=int((ms>1000/30).sum()))
            summaries.append(data)
    write(OUT/"commands.csv",summaries)


def grasp_audit(rows):
    """Report exposure and limits for only those episodes that actually reached the jaw."""
    results=[]
    for label,arm in split(rows,"policy").items():
        group=[r for r in arm if r["closure_peak"]]
        ok=[r for r in group if int(r["complete"])]
        def excess(column,limit):
            return sum(float(r[column])>limit for r in ok if r.get(column))
        results.append(dict(policy=label,n=len(arm),grasp=len(group),success=len(ok),
            strict=sum(int(r["strict_complete"]) for r in ok),
            qualified=sum(int(r["qualified"]) for r in ok),
            completed_push_gt2=excess("push_mm",2),completed_carry_slip_gt2=excess("slip_mm",2),
            closure_peak_mean_n=avg(group,"closure_peak"),
            peak_n=max(float(r["peak_pad_n"]) for r in arm),
            closure_mean_n=avg(group,"closure_n"),imbalance_n=avg(group,"imbalance_n"),
            episode_peak_mean_n=avg(group,"peak_pad_n"),
            additional_rad=avg(group,"additional_rad"),reopening=avg(group,"reopening"),
            push_mm=avg(group,"prelift_push_mm"),drift_mm=avg(group,"grip_drift_mm"),
            completed_s=avg(ok,"duration"),all_s=avg(arm,"duration"),all_compute_s=avg(arm,"elapsed")))
    write(OUT/"grasp.csv",results)


def timeline():
    """Display the denominator of the time advantage, including the censored HOME return."""
    events=index(read(OUT/"final-a"/"events.csv"))
    fig,ax=plt.subplots(figsize=(10,3.1))
    labels=["fsm","bc_A3_D4","act_A3"]
    for i,label in enumerate(labels):
        stamps={r["state"]:float(r["sim_s"]) for r in events["cube_3802007_"+label]}
        end="COMPLETE" if "COMPLETE" in stamps else "SAFE_STOP"
        names=["PLACE","VERIFY_SUPPORT","RETRACT","RETURN_HOME",end]
        for start,stop,c in zip(names,names[1:],(BLUE,TEAL,GOLD,"#8e85bb")):
            left,right=stamps[start],stamps[stop]
            ax.barh(i,right-left,left=left,color=c,label={"PLACE":"Lower","VERIFY_SUPPORT":"Verify and release","RETRACT":"Retract and verify","RETURN_HOME":"HOME and check"}[start] if i==0 else None,height=.6)
        ax.text(30.15,i,f"{stamps[end]:.2f}  {end}",va="center",fontsize=9)
    ax.axvline(30,ls="--",color=RED)
    ax.set(xlim=(16,33.5),xlabel="Elapsed simulation time (s)",
           title="3802007   |   Time from start of placement to recorded termination")
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.legend(ncol=4,loc="lower left",bbox_to_anchor=(0,1.09),frameon=False,fontsize=9)
    save(fig,"timeline")


def independent():
    rows=[r for j in SHARDS for r in reading(j)]
    freeze=load(OUT/"freeze.json")
    by=split(rows,"policy")
    names=freeze["labels"]
    assert set(by)==set(names)
    grasp_audit(rows)
    timeline()
    comparison=[]
    stage=[]
    causes=[]
    first=[]
    official=[j for j in JOBS]+["wide","all"]
    for group in official:
        v=[r for r in rows if group=="all" or group==r["group"] or group=="wide" and r["group"]!="narrow"]
        assert len(v)==len(names)*({"wide":90,"all":120}.get(group,30))
        first.extend(table(v,group))
        for label,x in split(v,"policy").items():
            for metric in ("complete","strict_complete","hold"):
                def mark(k):
                    return {int(r["seed"]):int(r[metric]) for r in v if r["policy"]==k}
                comparison.append(dict(group=group,reference="fsm",policy=label,metric=metric,
                                       **paired(mark("fsm"),mark(label))))
                reached={int(r["seed"]) for r in x if r["preclose"]}
                if reached:
                    def at_grasp(k):
                        return {s:value for s,value in mark(k).items() if s in reached}
                    comparison.append(dict(group=group,reference="fsm",policy=label,metric=metric+"_at_grasp",
                                           **paired(at_grasp("fsm"),at_grasp(label))))
            for key,gate in [("first_touch","GRASP"),("first_pair","GRASP"),("bilateral","GRASP"),
                             ("gate","GRASP"),("lift","LIFT"),("hold","LIFT"),("transfer","TRANSPORT"),
                             ("physical","RELEASE"),("verified","RELEASE"),("placed","RELEASE"),("home","RETURN_HOME"),
                             ("complete","GRASP"),("strict_complete","GRASP"),("collision",None),
                             ("drop",None),("recontact",None),("overload_step",None)]:
                for cond in ([False,True] if gate else [False]):
                    den=[r for r in x if not cond or gate in r["states"].split("|")]
                    n=sum(int(float(r.get(key) or 0)>0) for r in den)
                    stage.append(dict(group=group,policy=label,metric=key,
                                      denominator=gate if cond else "all",**rate(n,len(den))))
            for why,n in Counter(r["reason"] or r["stop"] for r in x if not int(r["complete"])).items():
                causes.append(dict(group=group,policy=label,reason=why,n=n))
    write(OUT/"independent.csv",first)
    write(OUT/"paired.csv",comparison)
    write(OUT/"stages.csv",stage)
    write(OUT/"test_failures.csv",causes)
    grouped=split(rows,"seed")
    assert len(grouped)==120
    changes=[]
    for seed,v in sorted(grouped.items()):
        assert len({r["initial"] for r in v})==len({r["preclose"] for r in v})==1
        assert all(bool(r["preclose"])==("GRASP" in r["states"].split("|")) for r in v)
        changes.append(dict(seed=seed,group=v[0]["group"],shape=v[0]["shape"],
                            **{r["policy"]:int(r["complete"]) for r in v}))
    write(OUT/"transitions.csv",changes)
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4))
    for i,name in enumerate(names):
        values=[v for v in first if v["policy"]==name and v["phase"] in JOBS]
        for ax,key in [(a,"k"),(b,"strict_complete")]:
            x=np.arange(len(JOBS))+.2*(i-(len(names)-1)/2)
            bar=ax.bar(x,[v[key] for v in values],.19,label=name,color=[BLUE,TEAL,GOLD,RED][i])
            ax.bar_label(bar,fontsize=8)
            ax.set_xticks(range(len(JOBS)),JOBS)
            ax.set_ylim(0,34)
    a.set_title("Complete incl. HOME  |  out of 30")
    b.set_title("Strict  |  out of 30")
    a.legend(fontsize=8)
    save(fig,"independent")
    dump(OUT/"summary.json",dict(total=len(rows),layouts=len(grouped),
         union=sum(any(int(r["complete"]) for r in v) for v in grouped.values()),
         no_grasp=sum(all("GRASP" not in r["states"].split("|") for r in v) for v in grouped.values()),
         by_policy=[r for r in first if r["phase"]=="all"]))


if __name__=="__main__":
    touch_detail()
    noise_audit()
    hardware()
    summary(sys.argv[1])
    if (OUT/"repeat/trials.csv").exists():
        random_control()
    if sys.argv[1]=="final":
        independent()
    command_audit(["contact",*SINGLE]+[j for j in ["check-"+k for k in SINGLE]+["joint","repeat",*SHARDS]
                                    if (OUT/j/"trials.csv").exists()])
