"""Compare stored time-only PPO and SAC episodes. Different scenes per batch."""
import json
from statistics import mean,stdev

import matplotlib.pyplot as plt
import numpy as np

from phase10_residual_archive import cfg, OUT, FIG, read, write
from phase10_residual_report import rate

METHODS = dict(R=("PPO","#2d597f"),S=("SAC","#b4542c"))


def training(method,rows):
    for seed in cfg.SEEDS:
        episodes = [r for r in rows if int(r["replica"])==seed]
        for batch in (0,1,2,3,None):
            part = [r for r in episodes if batch is None or int(r["batch"])==batch]
            n = len(part)
            entered = [r for r in part if int(r["decisions"])]
            assert n==(24 if batch is None else cfg.BATCH)
            record = dict(method=method,replica=seed,batch="all" if batch is None else batch,
                          episodes=n,entered=len(entered),decisions=sum(int(r["decisions"]) for r in part),
                          success=sum(float(r["score"])>0 for r in part),
                          reward=mean(float(r["score"]) for r in part),
                          elapsed_s=sum(float(r["elapsed"]) for r in part),
                          incidents=sum(cfg.incident(r) for r in part))
            for field,multiplier in (("peak_pad_n",1),("prelift_push_mm",1),("lower_delta",1000),
                                    ("close_delta",1000),("grip_drift_mm",1)):
                values = [float(r[field])*multiplier for r in entered if r.get(field)]
                record[field+("_x1000" if multiplier==1000 else "")] = mean(values) if values else None
            yield record


def compare_validation(method,rows):
    selected = [r for r in rows if r["policy"]==method]
    entered = [r for r in selected if int(r["decisions"])]
    assert len(selected)==6
    for scope,sample in [("all",selected),("entered",entered)]:
        for field in ("hold","complete","strict_complete","wrong","collision","drop","recontact"):
            yield dict(method=method,scope=scope,name=field,**rate(sample,field))
        for field in ("reward","duration","elapsed","peak_pad_n","prelift_push_mm","grip_drift_mm",
                      "lower_delta","close_delta","lower_ms","close_ms","residual_cost"):
            values = [float(r[field]) for r in sample if r.get(field)]
            if values:
                yield dict(method=method,scope=scope,name=field,n=len(values),mean=mean(values),
                           sd=stdev(values) if len(values)>1 else None,median=np.median(values),
                           min=min(values),max=max(values))


def figure(data):
    fig,axes = plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for k,(method,color) in METHODS.items():
        for ax,metric,label in zip(axes,("reward","success","close_delta_x1000"),
                                 ("Return per scene","Qualified holds / 6","Jaw correction (mrad)")):
            values = np.array([[r[metric] for r in data if r["method"]==k and r["batch"]==i]
                               for i in range(4)],float)
            x = np.arange(1,5)*cfg.BATCH
            avg,std = values.mean(1),values.std(1,ddof=1)
            ax.fill_between(x,avg-std,avg+std,color=color,alpha=.12,linewidth=0)
            ax.plot(x,avg,color=color,marker="o",label=method)
            ax.spines[["top","right"]].set_visible(False)
            ax.set(xticks=x,xlabel="Episodes per seed",ylabel=label)
            ax.grid(axis="y",alpha=.22)
    axes[0].legend(ncol=2,frameon=False)
    fig.suptitle("Training batches   /   matched scenes and seeds   /   mean ± SD across three seeds",
                 ha="left",x=.01,fontsize=12)
    fig.savefig(FIG/"sac_training.png",dpi=150)
    plt.close(fig)


def main():
    release = json.loads((OUT/"sac_protocol.json").read_text())
    records = [*training("R",[r for r in read(OUT/"train.csv") if r["policy"].startswith("R")]),
               *training("S",read(OUT/"sac_train.csv"))]
    write("sac_curves",records)
    figure(records)
    if release["validated"]:
        write("sac_metrics",[*compare_validation("R",read(OUT/"validation.csv")),
                             *compare_validation("S",read(OUT/"sac_validation.csv"))])


if __name__=="__main__":
    main()
