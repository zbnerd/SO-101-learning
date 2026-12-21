"""Summarize post-training observations from saved Kaggle output. No optimization or dispatch."""
from collections import Counter
from math import comb,sqrt
import numpy as np
from phase09_gates_cpu import read,write
from phase09_pitch_plots import plt,save as plot,TEAL,BLUE,ORANGE,GRAY
from phase10_rpl_notebook import OUT,FIG,save,load

TAGS="ABCDEG"
BASE=OUT/"sim2real-v2"


def interval(k,n):
    # Wilson score interval for a marginal proportion.
    z=1.959963984540054
    p=k/n
    d=1+z*z/n
    center=(p+z*z/(2*n))/d
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,center-half),min(1.,center+half)


def pair(left,right):
    if not left or left.keys()!=right.keys():
        raise ValueError("Missing matched observation")
    counts=Counter((left[k],right[k]) for k in left)
    wins,losses=counts[0,1],counts[1,0]
    n=wins+losses
    p=min(1.,2*sum(comb(n,j) for j in range(min(wins,losses)+1))/2**n)
    return dict(n=len(left),retained=counts[1,1],gain=wins,loss=losses,failed=counts[0,0],
                change_pp=100*(wins-losses)/len(left),exact_p=p)


def validate_cases(cases):
    # Each branch must have identical observations and scoring masks.
    reference={}
    for tag in TAGS:
        cohort=[r for r in cases if r["stage"]==tag]
        index={r["uid"]:tuple(r[k] for k in ("domain","group","shape","present","mask_px")) for r in cohort}
        if len(index)!=304 or len(cohort)!=304 or (reference and index!=reference):
            raise ValueError("Missing, repeated or inconsistent scene")
        reference=index
        for r in cohort:
            valid=int(r["present"])
            detected=int(r["detections"])>0
            if (valid not in (0,1) or valid!=(int(r["mask_px"])>0) or
                    detected!=(float(r["confidence"])>=.25) or
                    int(r["false_alarm"])!=(not valid and detected) or
                    int(r["hit"])!=(valid and detected and float(r["top_iou"])>=.5)):
                raise ValueError("Inconsistent label or decision")
            if r["domain"]=="sim":
                uid=r["uid"]
                twin=uid[:-1]+str(1-valid)
                if not uid.endswith("-"+str(valid)) or twin not in index or index[uid][:3]!=index[twin][:3]:
                    raise ValueError("Missing simulation pair")


def compare():
    field=OUT/"field-v2"
    cases=read(field/"field.csv")
    assert len(cases)==len({(r["stage"],r["uid"]) for r in cases})==1824
    assert all(r["stage"] in TAGS and 0<=float(r["top_iou"])<=1 for r in cases)
    validate_cases(cases)
    receipt=load(OUT/"receipt-v2/receipt.json")
    hashes=load(field/"field.json")["sha256"]
    assert receipt["verified"] and len(receipt["models"])==6
    assert {k["model"][-1]:k["files"]["final.pt"] for k in receipt["models"]}==hashes
    by_domain={}
    table=[]
    for label,n in (("real",64),("sim",120),("round_bin",60),("square_bin",60),
                    ("narrow",30),("cube",30),("bin",30),("both",30)):
        for tag in TAGS:
            rows=[r for r in cases if r["stage"]==tag and label in (r["domain"],r["group"],r["shape"])]
            pos=[r for r in rows if int(r["present"])]
            neg=[r for r in rows if not int(r["present"])]
            assert len(pos)==n and len(neg)==(0 if label=="real" else n)
            hit={r["uid"]:int(r["hit"]) for r in pos}
            assert all(int(r["hit"])==int(float(r["top_iou"])>=.5 and float(r["confidence"])>=.25) for r in pos)
            total=sum(hit.values())
            lo,hi=interval(total,n)
            area=[int(r["mask_px"]) for r in pos]
            rec=dict(stage=tag,domain=label,n=n,hits=total,rate=total/n,lo=lo,hi=hi,
                     no_detection=sum(int(r["detections"])==0 for r in pos),
                     multiple=sum(int(r["detections"])>1 for r in pos),
                     mask_px_min=min(area),mask_px_median=float(np.median(area)),mask_px_max=max(area),
                     mean_top_iou=float(np.mean([float(r["top_iou"]) for r in pos])),
                     false_alarms=sum(int(r["false_alarm"]) for r in neg) if neg else "",negatives=len(neg))
            table.append(rec)
            by_domain.setdefault(label,{})[tag]=hit
            if label=="sim":
                noalarm={r["uid"][:-2]:1-int(r["false_alarm"]) for r in neg}
                paired={k[:-2]:v*noalarm[k[:-2]] for k,v in hit.items()}
                by_domain.setdefault("sim_pair",{})[tag]=paired
                rec["pairs_correct"]=sum(paired.values())
    comparisons=[]
    for key in ("real","sim","sim_pair"):
        for a,b in ("BA","BC","BD","BE","BG","CG","DE"):
            comparisons.append(dict(domain=key,before=a,after=b,**pair(by_domain[key][a],by_domain[key][b])))
    prev=0.
    for i,row in enumerate(sorted(comparisons,key=lambda r:r["exact_p"])):
        prev=min(1.,max(prev,(len(comparisons)-i)*row["exact_p"]))
        row["holm_p"]=prev
    write(BASE/"scores.csv",table)
    write(BASE/"paired.csv",comparisons)
    save(BASE/"scores.json",dict(version=2,stages=list(TAGS),summary=table,comparisons=comparisons,
                                 confidence=.25,iou=.5,real_labels="unverified outline proxies",hardware_trials=0))
    return table


def figure(rows):
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.2),layout="constrained")
    for ax,key,title,color in zip(axes,("real","sim","sim"),
             ("Real video · proxy outlines","MuJoCo · bin present","MuJoCo · false alarms"),(TEAL,BLUE,ORANGE)):
        selected=[r for r in rows if r["domain"]==key]
        negative=ax is axes[2]
        k=np.array([r["false_alarms"] if negative else r["hits"] for r in selected])
        n=selected[0]["n"]
        rates=k/n*100
        x=np.arange(len(k))
        limits=np.array([interval(j,n) for j in k]).T*100
        ax.bar(x,rates,color=color,width=.7)
        ax.errorbar(x,rates,yerr=np.maximum(0,np.vstack([rates-limits[0],limits[1]-rates])),
                    fmt="none",capsize=3,color="#27394b")
        for a,b,v in zip(x,limits[1],k):
            ax.text(a,b+2,str(v),ha="center",weight="bold")
        ax.set(xticks=x,xticklabels=list(TAGS),ylim=(0,119),yticks=[0,25,50,75,100],
               ylabel=f"Percent of {n} scenes")
        ax.set_title(title)
    fig.suptitle("SO-101 destination masks    /    counts above bars, 95% Wilson intervals",weight="bold")
    plot(fig,FIG/"sim2real_v2_field")


if __name__=="__main__":
    figure(compare())
