"""Offline roll-up of immutable CSV results. Only paired physical completions count."""
import json
import math
import numpy as np
from collections import Counter
from io import BytesIO
from zipfile import ZipFile
from scipy.stats import binomtest
from phase09_gates_analysis import OUT, FIG, load, write, save, plot, plt
from phase09_pair_collect import risk

GROUPS=("narrow","cube","bin","both")
KEYS=("detected","first_bin","selected","select_ok","recovery","plan","down","bilateral","gate",
      "lift","hold","transfer","placed","physical","verified","home","first","complete","strict_complete",
      "collision","unexpected","wrong","drop","recontact")
def wilson(n,k):
    z=1.95996398454
    p=k/n
    d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    r=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return max(0,mid-r),min(1,mid+r)


def paired():
    plan=json.loads((OUT/"freeze.json").read_text())
    policies=plan["labels"]
    pool={}
    for job,scenes in plan["jobs"].items():
        records=load(job+"/trials")
        expected={(int(x["seed"]),k):x for x in scenes for k in policies}
        for r in records:
            key=(int(r["seed"]),r["policy"])
            e=expected.pop(key)
            assert e["scene"]==r["scene"] and e["group"]==r["group"] and key not in pool
            pool[key]=r
        assert not expected
    assert len(pool)==1225
    regress=set(plan["regression"])
    all_s=sorted({s for s,_ in pool})
    assert len(all_s)==175 and len(regress)==55
    assert len({r["initial"] for r in pool.values()})==175
    for s in all_s:
        assert len({pool[s,k]["initial"] for k in policies})==1
    stats,changes,miss=[],[],[]
    for g in (*GROUPS,"all","regression"):
        seeds=[s for s in all_s if (s in regress)==(g=="regression") and
               (g not in GROUPS or pool[s,"H"]["group"]==g)]
        n=len(seeds)
        assert n==dict(all=120,regression=55).get(g,30)
        successes={k:{s for s in seeds if pool[s,k]["complete"]=="1"} for k in policies}
        union=set.union(*successes.values())
        for k in policies:
            win=successes[k]
            gain,loss=win-successes["H"],successes["H"]-win
            if g in ("all","regression"):
                for s in sorted(gain|loss):
                    changes.append(dict(sample=g,seed=s,policy=k,change="gain" if s in gain else "loss",
                        baseline=pool[s,"H"]["reason"] or "complete",new=pool[s,k]["reason"] or "complete"))
            sample=[pool[s,k] for s in seeds]
            counts={key:sum(int(r[key] or 0) for r in sample) for key in KEYS}
            lo,hi=wilson(n,len(win))
            def avg(key):
                return float(np.mean([float(r[key]) for r in sample]))
            restored=sum(int(r["look_count"])>0 for r in sample)
            stats.append(dict(group=g,policy=k,n=n,**counts,first_clear=sum(r["top"]=="clear" for r in sample),
                look_trials=restored,risk=sum(risk(r) for r in sample),avg_peak_n=avg("peak_pad_n"),
                elapsed_s=avg("elapsed"),simulation_s=avg("duration"),rate=len(win)/n,low95=lo,high95=hi,
                gain=len(gain),loss=len(loss),union=len(union),conditional=len(win)/len(union) if union else None,
                exact_p=binomtest(len(gain),len(gain|loss)).pvalue if gain or loss else 1.))
            if g in ("all","regression"):
                miss.extend(dict(group=g,policy=k,reason=r,n=c) for r,c in
                            Counter("complete" if r["complete"]=="1" else r["reason"] or r["stop"] for r in sample).most_common())
    write(OUT/"paired.csv",stats)
    write(OUT/"changes.csv",changes)
    write(OUT/"failures.csv",miss)
    print([(r["group"],r["policy"],r["complete"],r["strict_complete"],r["gain"],r["loss"],r["risk"]) for r in stats[-14:]])
    table=np.array([[r["complete"] for r in stats if r["policy"]==k and r["group"] in GROUPS] for k in policies])
    fig,ax=plt.subplots(figsize=(7,4.3),layout="constrained")
    m=ax.imshow(table,cmap="Blues",vmin=0,vmax=30,aspect="auto")
    for (i,j),v in np.ndenumerate(table):
        ax.text(j,i,f"{v} / 30",ha="center",va="center",color="white" if v>=16 else "#18314c")
    ax.set_yticks(range(len(policies)),policies)
    ax.set_xticks(range(4),["Narrow","Cube","Bin","Both"])
    ax.set_title("9s  |  Physical completions on 120 held-out scenes",loc="left")
    fig.savefig(FIG/"paired.png",dpi=150)
    plt.close(fig)


def storage():
    sizes=load("ledger/sizes")
    cases={x["seed"]:x for x in load("ledger/trials") if x["policy"]=="on"}
    assert len(cases)==len(sizes)==10
    assert all(x["same"]==x["rng"]=="1" for x in sizes)
    ok=[r for r in sizes if cases[r["seed"]]["complete"]=="1"]
    fields=("raw_A","npz_B","zstd","ref_C","reconstruct_D","rgb_raw","rgb_bytes","rgb_png","rle_zstd","seg_zstd",
            "parquet_physics","physics_bytes","steps","frames","plans_bytes","depth_bytes","contact_bytes",
            "native_equal","native_total","baseline_s","observer_s","total_s")
    total={k:sum(float(r[k] or 0) for r in sizes) for k in fields}
    info=dict(episodes=len(sizes),complete=len(ok),payload=total,average_B=total["npz_B"]/10,
              seconds_ok=sum(int(r["steps"])/600 for r in ok),observer_overhead=total["observer_s"]/total["baseline_s"]-1,
              full_overhead=total["total_s"]/total["baseline_s"]-1,reference="Zstd payload + 32 bytes per ref, no container overhead")
    save(OUT/"storage.json",info)
    project=[]
    for secs in (30,60,90):
        for n in (100,600,1000,5000,10000):
            for k in fields[:5]:
                unit=sum(float(r[k]) for r in ok)/info["seconds_ok"]*secs
                per=math.floor(12.e9/unit)
                project.append(dict(seconds=secs,episodes=n,method=k,estimated_GB=unit*n/1e9,
                              episodes_per_12GB=per,blocks=math.ceil(n/per),observed_mixed_GB=total[k]*n/1.e10))
    write(OUT/"projection.csv",project)
    plot("storage","9u  |  Ten pilot episodes, identical content except D",
         ["A   Array payloads","B   NPZ + logs","Zstd + logs","C   References (estimate)","D   Omit replay RGB (rejected)"],
         [round(total[k]/1.e6,2) for k in fields[:5]],420,"Decimal MB, excluding manifest")
    print(info)


def chain():
    old={r["seed"]:r for r in load("seeds")}
    items=load("chain/trials")
    choices=load("chain/options")
    rows=[]
    for x in items:
        s=x["seed"]
        assert old[s]["initial"]==x["initial"]
        c=[a for a in choices if a["seed"]==s]
        pick=[a for a in c if a["selected"]=="1"]
        def outcome(r):
            return "COMPLETE" if r["complete"]=="1" else r["reason"] or r["stop"]
        row=dict(seed=s,before=old[s]["fsm"],after=outcome(x),choices=len(c),
                 **{k:sum(int(a[k]) for a in c) for k in ("T1","lift","T2","T3","T4")},selected=pick[0]["rank"] if pick else None,
                 preview_ms=sum(float(a["ms"]) for a in c),elapsed_s=x["elapsed"],strict=x["strict_complete"],risk=int(risk(x)))
        if (OUT/"tilts/trials.csv").exists():
            new,=[r for r in load("tilts/trials") if r["seed"]==s]
            assert new["initial"]==x["initial"]
            row.update(angles=outcome(new),same_preclose=(x["preclose"]==new["preclose"]
                       if x["preclose"] and new["preclose"] else None),
                       angles_s=new["elapsed"],angles_strict=new["strict_complete"],angles_risk=int(risk(new)),
                       angles_steps=new["steps"],t5_steps=x["steps"],angles_hold=new["hold"],t5_hold=x["hold"],
                       angles_push_mm=new["push_mm"],t5_push_mm=x["push_mm"])
            def read_replay(job,r):
                with ZipFile(FIG/job/"replay.zip") as z:
                    with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as data:
                        return {k:data[k] for k in ("command","q","time","cube","sensor")}
            a,b=read_replay("tilts",new),read_replay("chain",x)
            assert np.array_equal(a["q"][0],b["q"][0]) and np.array_equal(a["cube"][0],b["cube"][0])
            for k in a:
                row["same_"+k]=bool(len(a["command"])) and np.array_equal(a[k],b[k])
        rows.append(row)
    write(OUT/"chain_summary.csv",rows)
    if "angles" in rows[0]:
        assert len(rows)==len({r["seed"] for r in rows})==10
        comparison={}
        for job in ("tilts","chain"):
            raw=load(job+"/trials")
            completed=[r for r in raw if int(r["complete"])]
            n=len(raw)
            assert n==len(rows)
            comparison[job]=dict(n=n,complete=len(completed),strict=sum(int(r["strict_complete"]) for r in raw),
                risk=sum(int(risk(r)) for r in raw),issued_no_command=sum(int(r["steps"])==0 for r in raw),
                mean_wall_s=np.mean([float(r["elapsed"]) for r in raw]),
                complete_wall_s=np.mean([float(r["elapsed"]) for r in completed]),
                complete_sim_s=np.mean([float(r["duration"]) for r in completed]))
        save(OUT/"chain_paired.json",dict(regression_only=True,methods=comparison,
             gain=[r["seed"] for r in rows if r["angles"]!="COMPLETE" and r["after"]=="COMPLETE"],
             loss=[r["seed"] for r in rows if r["angles"]=="COMPLETE" and r["after"]!="COMPLETE"],
             strict_gain=[r["seed"] for r in rows if r["angles_strict"]=="0" and r["strict"]=="1"],
             strict_loss=[r["seed"] for r in rows if r["angles_strict"]=="1" and r["strict"]=="0"],
             identical_replay=[r["seed"] for r in rows if all(r["same_"+k] for k in ("command","q","cube","time","sensor"))]))
        fig,(left,right)=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
        for key,label,color,offset in [("angles","Pitch","#177461",-.18),("after","T5","#2b5e88",.18)]:
            idx="tilts" if key=="angles" else "chain"
            record=comparison[idx]
            vals=[record[k] for k in ("complete","strict","issued_no_command")]
            left.bar_label(left.bar(np.arange(3)+offset,vals,.34,label=label,color=color),padding=3)
            seconds=record["mean_wall_s"]
            right.bar_label(right.bar([label],[seconds],.64,color=color),fmt="%.2f",padding=3)
        left.set_xticks(range(3),["Complete","Strict","No motion"])
        left.set_ylim(0,11)
        left.set_ylabel("Scenes out of ten")
        left.legend(frameon=False,ncol=2)
        right.set_ylabel("Mean wall time per scene (s)")
        right.set_ylim(0,65)
        for a in (left,right):
            a.spines[["top","right"]].set_visible(False)
        fig.suptitle("Pitch fallback vs. full lookahead   |   10 paired diagnostic scenes")
        fig.savefig(FIG/"pitch.png",dpi=145)
        plt.close(fig)
    plot("chain","9t  |  Preflight stages on ten diagnostic scenes",["Generated","Entry","Lift","Carry","Release + retract","HOME"],
        [sum(r[k] for r in rows) for k in ("choices","T1","lift","T2","T3","T4")],65,"Candidate count, no execution implied")


if __name__=="__main__":
    paired()
    storage()
    chain()
