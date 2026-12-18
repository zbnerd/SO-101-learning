"""10f. Exposure and physical outcomes from the sealed new fault set."""
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from phase10_residual_exposure import EVENTS
from phase10_residual_report import OUT, FIG, read, write, rate, NAMES, COLORS


def measurements(rows):
    rates = []
    effects = []
    for k in "ER":
        assigned = [r for r in rows if r["policy"]==k]
        exposed = [r for r in assigned if int(r["exposed"])]
        hazard = [r for r in exposed if int(r["inhibit"])]
        recover = [r for r in exposed if not int(r["inhibit"])]
        for cohort,records,keys in [
                ("assigned",assigned,("exposed","false_permission","incident","complete")),
                ("exposed",exposed,("ok","false_permission","incident")),
                ("hazard",hazard,("ok","false_permission","complete")),
                ("recoverable",recover,("ok","strict_complete","false_permission"))]:
            for key in keys:
                rates.append(dict(policy=k,scope=cohort,stage=key,**rate(records,key)))
    lookup = {(r["seed"],r["policy"]):r for r in rows}
    for seed in sorted({s for s,_ in lookup}):
        e,r = [lookup[seed,k] for k in "ER"]
        assert e["initial"]==r["initial"] and e["scene"]==r["scene"]
        assert e["fault"]==r["fault"] and e["inhibit"]==r["inhibit"]
        pair = dict(seed=seed,fault=e["fault"],inhibit=e["inhibit"],
                    both_exposed=int(int(e["exposed"]) and int(r["exposed"])),
                    E=e["verdict"],R=r["verdict"],E_reason=e["reason"],R_reason=r["reason"])
        for name in ("exposed","ok","complete","strict_complete","peak_pad_n","prelift_push_mm",
                     "grip_drift_mm","duration","elapsed","since_entry","reward"):
            if r.get(name) and e.get(name):
                pair["delta_"+name] = float(r[name])-float(e[name])
        effects.append(pair)
    return rates,effects


def chart(rows):
    outcomes = dict(recovered="#007764",safe_stop="#4569a6",recovery_failed="#df9926",
                    not_reached="#b2bcc6",unsafe="#be213a")
    fig, axes = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    for ax,k in zip(axes,"ER"):
        counts = Counter((r["fault"],r["verdict"]) for r in rows if r["policy"]==k)
        left = np.zeros(len(EVENTS))
        for outcome,color in outcomes.items():
            y = [counts[fault,outcome] for fault in EVENTS]
            ax.barh(EVENTS,y,left=left,label=outcome.replace("_"," "),color=color)
            left += y
        assert np.all(left==4)
        ax.set(xticks=range(5),xlim=(0,4),xlabel="Assigned scenes",title=NAMES[k])
        ax.invert_yaxis()
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,fontsize=8,frameon=False)
    fig.savefig(FIG/"v2_exposure.png",dpi=160)
    plt.close(fig)


def friction(rows):
    chosen = [r for r in rows if r["fault"]=="friction"]
    data = []
    fields = ("seed","policy","exposed","failure","reason","verdict","since_entry","peak_pad_n",
              "grip_drift_mm","max_rise_mm","steps","collision","drop","recontacts")
    for r in sorted(chosen,key=lambda x:(x["seed"],x["policy"])):
        row = {k:r[k] for k in fields}
        if int(r["exposed"]):
            row["ms_from_lift"] = int(r["since_entry"])*1000/600
        data.append(row)
    write("v2_friction",data)
    fig,axes = plt.subplots(1,3,figsize=(11,3.1),layout="constrained")
    common = sorted({r["seed"] for r in data if int(r["exposed"])})
    for ax,name,unit in zip(axes,("peak_pad_n","grip_drift_mm","ms_from_lift"),
                            ("Peak pad force (N)","Peak relative drift (mm)","Time from LIFT (ms)")):
        for k in "ER":
            samples = [r for r in data if r["policy"]==k and int(r["exposed"])]
            ax.scatter([common.index(r["seed"])+(0.07 if k=="R" else -.07) for r in samples],
                       [float(r[name]) for r in samples],s=44,label=k,color=COLORS[k],zorder=2)
        ax.set(xticks=range(len(common)),xticklabels=[s[-3:] for s in common],ylabel=unit,
               xlabel="Exposed seed (3504...)")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylim(0,1.10*max([float(r[name]) for r in data if int(r["exposed"])] or [1.]))
    axes[1].legend(frameon=False,ncol=2,loc="lower left")
    fig.savefig(FIG/"v2_friction.png",dpi=160)
    plt.close(fig)


def main():
    gate = json.loads((OUT/"v2_residual_gate.json").read_text())
    if not (gate["exact_train"] and gate["exact_model"]):
        raise ValueError("Replay or weights differ. No independent observations.")
    rows = read(OUT/"v2_fault.csv")
    rates,pairs = measurements(rows)
    write("v2_rates",rates)
    write("v2_pairs",pairs)
    chart(rows)
    friction(rows)


if __name__=="__main__":
    main()
