"""Post-hoc comparison of measured commands and matched context at handoff. No new actions."""
from collections import Counter, defaultdict
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from phase10_choice import ARMS
from phase10_hybrid_report import read_all,number
from phase10_hybrid_baseline import OUT,FIG,csv_rows,write
from phase10_hybrid_protocol import RESIDUAL


def choose(cases):
    if "select" not in next(iter(cases.values())):
        return
    receipts = []
    for s,v in sorted(cases.items()):
        m = v["select"]
        action = m.get("choice")
        row = dict(seed=s,group=m["group"],choice=action or "before_choice",
                   success=number(m,"complete"),baseline=number(v["E"],"complete"),
                   oracle=max(number(v[k],"complete") for k in ("E","transfer")))
        if action:
            p = json.loads(m["prob"])
            assert ARMS[int(np.argmax(p))]==action
            row.update(zip(ARMS,p))
        base = {"expert":"E","transfer":"transfer","":"E"}.get(action)
        if base:
            row.update(trajectory_match=int(v[base]["sha256"]==m["sha256"]),
                       outcome_match=int(number(v[base],"complete")==row["success"]))
        receipts.append(row)
    write(OUT/"decisions.csv",receipts)
    groups = ("narrow","cube","bin","both")
    fig,ax = plt.subplots(figsize=(9,4),layout="constrained")
    offset = np.zeros(len(groups))
    for k,c in zip(("before_choice",*ARMS),("#d9dfe6","#16697a","#ef9c51","#874d98")):
        x = [sum(r["group"]==g and r["choice"]==k for r in receipts) for g in groups]
        bars = ax.barh(groups,x,left=offset,color=c,label=k)
        ax.bar_label(bars,labels=[str(n) if n else "" for n in x],label_type="center",
                     color="white" if k in ("expert","vision") else "#182738")
        offset += x
    ax.invert_yaxis()
    ax.set(xlim=(0,30),title="One decision at grasp   /   30 assigned episodes per distribution")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.1),frameon=False,ncol=4)
    fig.savefig(FIG/"decisions.png",dpi=160)
    plt.close(fig)


def effects(cases):
    all_steps = defaultdict(list)
    for f in ("diffusion","residual"):
        src = OUT/(f+"_steps.csv")
        if not src.exists():
            continue
        for r in csv_rows(src):
            if int(r["applied"]):
                all_steps[r["track"]].append(r)
    def steps(row):
        return sorted(all_steps[row["track"]],key=lambda a:int(a["step"]))
    rows = []
    policies = ["scratch",*(k for k in RESIDUAL if k in next(iter(cases.values())))]
    for s,pair in sorted(cases.items()):
        ref = pair["transfer"]
        a = steps(ref)
        for k in policies:
            m = pair[k]
            b = steps(m)
            assert len(a)==number(ref,"learned") and len(b)==number(m,"learned")
            row = dict(seed=s,group=m["group"],policy=k,transfer_frames=len(a),frames=len(b),
                       hold_delta=number(m,"hold")-number(ref,"hold"),
                       complete_delta=number(m,"complete")-number(ref,"complete"),
                       transfer_stop=ref["reason"] if not number(ref,"complete") else "",
                       stop=m["reason"] if not number(m,"complete") else "")
            rows.append(row)
            if not a or not b:
                continue
            n = min(len(a),len(b))
            for x,y in zip(a[:n],b[:n],strict=True):
                assert x["frame"]==y["frame"] and x["step"]==y["step"]
            assert a[0]["rgb"]==b[0]["rgb"]
            def delta(key):
                return np.array([float(y[key])-float(x[key]) for x,y in zip(a[:n],b[:n])])
            row.update(max_djaw_mrad=1e3*max(abs(delta("jaw_cmd"))),
                       final_dgap_mm=delta("gap_mm")[-1],common=n,
                       peak_delta_n=float(m["peak_pad_n"])-float(ref["peak_pad_n"]))
            if k in RESIDUAL:
                row["max_residual_mrad"] = 1e3*max(abs(float(r["jaw_delta"])) for r in b)
    write(OUT/"handoff.csv",rows)
    changes = [r for r in rows if r["complete_delta"] and r["policy"]=="scratch"]
    examples = [next(r["seed"] for r in changes if r["complete_delta"]==value) for value in (-1,1)]
    fig,axs = plt.subplots(3,2,figsize=(11,7),layout="constrained",sharex=True)
    for i,s in enumerate(examples):
        axs[0,i].set_title(f"Seed {s}   /   transfer "+("gain" if i==0 else "loss"))
        for k,c in zip(("scratch","transfer"),("#cc6536","#11697b")):
            x = steps(cases[s][k])
            for j,key,label in ((0,"jaw_cmd","Command (rad)"),(1,"gap_mm","Opening (mm)")):
                axs[j,i].plot([float(r[key]) for r in x],color=c,label=k)
                axs[j,i].set_ylabel(label)
            for side,style in (("left","-"),("right","--")):
                axs[2,i].plot([float(r[side]) for r in x],style,color=c,label=k+" "+side)
        axs[0,i].legend(frameon=False)
        axs[2,i].set(ylabel="Pad force (N)",xlabel="Closure command at 30 Hz")
    axs[2,0].legend(frameon=False,ncol=2,fontsize=8)
    fig.savefig(FIG/"jaw_effect.png",dpi=155)
    plt.close(fig)
    return Counter((r["policy"],r["complete_delta"]) for r in rows)


if __name__=="__main__":
    cases = read_all()
    choose(cases)
    print(effects(cases))
