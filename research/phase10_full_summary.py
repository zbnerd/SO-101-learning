"""Statistics on the private CPU receipts. No frame, teacher or training access."""
from math import ceil
import csv
from phase10_rpl_notebook import FIG,OUT,load,save
from phase09_pitch_plots import plt,save as plot,TEAL,BLUE,ORANGE
from phase09_gates_cpu import write


def report():
    c=load(OUT/"census/census.json")
    rows=c["counts"]
    train,valid=sum(r["unique"] for r in rows[:2]),sum(r["unique"] for r in rows[2:])
    n=train+valid
    with (OUT/"census/blocks.csv").open() as f:
        blocks=list(csv.DictReader(f))
    assert [int(x["block"]) for x in blocks]==list(range(289))
    assert sum(int(x["unique"]) for x in blocks)==n and c["test_examples"]==0
    assert all(r["valid"]==sum(r[k] for k in ("unique","duplicate","black")) for r in rows)
    q=load(OUT/"consensus/quality.json")
    commands=load(OUT/"command-bank/commands.json")
    path=OUT/"full-scale"
    path.mkdir(exist_ok=True)
    timing=[]
    for stage,count,rates in (("two_teachers",n,[150,300,600]),("train_overhead_upper",rows[0]["unique"],[100,150,200]),
                              ("train_both_upper",train,[100,150,200]),("val_overhead_upper",rows[2]["unique"],[100,200])):
        for rate in rates:
            timing.append(dict(stage=stage,images=count,assumed_combined_images_s=rate,hours=count/rate/3600))
    write(path/"estimates.csv",timing)
    windows=sum(x["windows"] for x in commands["counts"])
    write(path/"action_estimates.csv",[dict(models=4,windows=windows,assumed_combined_windows_s=r,
          hours=windows/r/3600) for r in (200,400,800)])
    sizes=[m["bytes"] for m in load(OUT/"receipt-v2/receipt.json")["models"]]
    save(path/"cost.json",dict(proposals=n,train_unique=train,val_unique=valid,
         prior_artifacts_max_bytes=max(sizes),raw_mask_bits_packed_bytes=n*1536,flag_bytes=c["flag_bytes"],
         train_overhead_step_upper=ceil(rows[0]["unique"]/16),actual_train_count=None,
         rates_are_scenarios=True,scope="pre-labeling, no GPU measurement"))
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,title,names,data,colors in (
       (axes[0],"Train · unique RGB images",["Overhead","Wrist"],[r["unique"] for r in rows[:2]],[BLUE,TEAL]),
       (axes[1],"Validation · agreement with proxy",["Single","Dual","Track"],[v["hit50"] for v in q["counts"].values()],[BLUE,TEAL,ORANGE]),
       (axes[2],"Train · command windows",["All","Carry proxy"],[commands["counts"][0][k] for k in ("windows","weak")],[BLUE,ORANGE])):
        bars=ax.bar(names,data,color=colors)
        ax.set_title(title)
        labels=[f"{n:,}" for n in data]
        if ax is axes[1]:
            labels=[f'{r["hit50"]}/{r["retained"]}' for r in q["counts"].values()]
            ax.set_ylabel("Hits among retained (64 panels)")
        ax.bar_label(bars,labels=labels,padding=4)
        ax.set_ylim(0,max(data)*1.2)
    plot(fig,FIG/"full_scan")


if __name__=="__main__":
    report()
