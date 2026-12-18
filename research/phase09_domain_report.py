"""9r-b. Summaries of paired, frozen inference only. No training or local rollout."""
import csv
import math
import numpy as np
from phase09_range_report import split
from phase09_range_archive import ROOT, read
from phase09_mujoco import NAMES

OUT = ROOT/"results/phase09-domain-probe-v1"
FIG = ROOT/"figures/phase09/domain_probe"


def write(out,name,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ratio(a,b):
    return None if not b else a/b


def summary(records):
    for (source,model,mode),rows in split(records,("source","model","mode")):
        def total(k):
            return sum(float(r[k]) for r in rows)
        n = int(total("n"))
        r = dict(source=source,model=model,mode=mode,n=n,episodes=len(rows),
                 wall_ms=1000*total("wall")/n,closer=int(total("closer")),
                 jaw_shift_rms=math.sqrt(total("jaw_shift_sse")/n),
                 jaw_shift_mean=total("jaw_shift_deg")/n,
                 all_shift_rms=math.sqrt(total("joint_shift_sse")/n/6))
        if mode=="normal":
            cm = np.array([[int(total(f"n{i}{j}")) for j in range(3)] for i in range(3)])
            assert cm.sum()==n-len(rows)
            diff = [(int(x["policy_first"])-int(x["expert_first"]))/30
                    for x in rows if x["expert_first"] and x["policy_first"]]
            r.update(rmse=math.sqrt(total("sse")/(6*n)),mae=total("absolute")/(6*n),
                     jaw_rmse=math.sqrt(total("jaw_sse")/n),jaw_mae=total("jaw_absolute")/n,
                     precision=ratio(cm[0,0],cm[:,0].sum()),recall=ratio(cm[0,0],cm[0].sum()),
                     f1=ratio(2*cm[0,0],cm[0].sum()+cm[:,0].sum()),
                     open_recall=ratio(cm[2,2],cm[2].sum()),
                     false_close=ratio(cm[1:,0].sum(),cm[1:].sum()),
                     onset_pairs=len(diff),onset_bias_s=np.mean(diff) if diff else None,
                     onset_mae_s=np.mean(np.abs(diff)) if diff else None,
                     **{f"n{i}{j}":cm[i,j] for i in range(3) for j in range(3)})
        yield r


def lags(rows):
    for (source,stage),group in split(rows,("source","stage")):
        for joint in NAMES:
            scores = {int(k):sum(float(r[joint]) for r in cell)/sum(int(r["n"]) for r in cell)
                      for (k,),cell in split(group,("lag",))}
            lag = min(scores,key=lambda x:(scores[x],abs(x)))
            yield dict(source=source,stage=stage,joint=joint,lag=lag,ms=lag*1000/30,
                       diff_deg=math.degrees(math.sqrt(scores[lag])),
                       zero_deg=math.degrees(math.sqrt(scores[0])))


def figures(rows):
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(FIG/(name+".png"),dpi=145,bbox_inches="tight")
        plt.close(fig)
    hist = read(OUT/"bins.csv")
    fig,axes = plt.subplots(3,3,figsize=(12,8))
    fields = ["q_"+k for k in NAMES]+["tcp_x_mm","tcp_y_mm","tcp_z_mm"]
    for ax,key in zip(axes.flat,fields):
        for (k,),v in split([x for x in hist if x["field"]==key],("source",)):
            y = np.array([int(r["count"]) for r in v])
            x = [float(r["left"]) for r in v]+[float(v[-1]["right"])]
            ax.stairs(100*y/y.sum(),x,label=k,linewidth=1.5)
        ax.set_title(key+(" (deg)" if key.startswith("q") else ""))
        ax.set_ylabel("% of frames")
    axes[0,0].legend(fontsize=8)
    finish(fig,"distributions")
    models = sorted({r["model"] for r in rows})
    for source in ("sim","real_val"):
        fig,axes = plt.subplots(2,3,figsize=(10,6.2))
        for ax,m in zip(axes.flat,models):
            r, = [r for r in rows if (r["model"],r["source"],r["mode"])==(m,source,"normal")]
            cm = np.array([[r[f"n{i}{j}"] for j in range(3)] for i in range(3)])
            frac = cm/np.maximum(1,cm.sum(1,keepdims=True))
            ax.imshow(frac,vmin=0,vmax=1,cmap="Blues")
            for (i,j),v in np.ndenumerate(cm):
                ax.text(j,i,str(v),ha="center",va="center",color="white" if frac[i,j]>.5 else "#18324a")
            labels = ["close","hold","open"]
            ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,
                   title=m,xlabel="Predicted",ylabel="Reference")
        fig.suptitle(source+" | Gripper events · counts and row fractions")
        finish(fig,"confusion_"+source)
    modes = ["black","fixed","swap","no_top","no_wrist","no_history",
             "minus","plus","absent","small","large"]
    fig,axes = plt.subplots(2,1,figsize=(11,6.5),gridspec_kw={"height_ratios":[1,1.3]})
    for ax,source in zip(axes,("real_val","sim")):
        keys = modes if source=="sim" else modes[:6]
        table = {(r["model"],r["mode"]):r["jaw_shift_rms"] for r in rows if r["source"]==source}
        x = np.array([[table[m,k] for k in keys] for m in models])
        ax.imshow(np.log10(np.maximum(1e-5,x)),aspect="auto",cmap="YlGnBu",vmin=-4,vmax=1)
        for (i,j),v in np.ndenumerate(x):
            ax.text(j,i,f"{v:.4f}",color="white" if v>.04 else "black",ha="center",va="center",fontsize=8)
        ax.set(yticks=range(6),yticklabels=models,xticks=range(len(keys)),xticklabels=keys,
               title=source+" | Gripper change RMS (deg) · log colour scale")
    finish(fig,"sensitivity")


if __name__=="__main__":
    rows = list(summary(read(OUT/"responses.csv")))
    write(OUT,"aggregate.csv",rows)
    write(OUT,"lag_minima.csv",list(lags(read(OUT/"lags.csv"))))
    figures(rows)
