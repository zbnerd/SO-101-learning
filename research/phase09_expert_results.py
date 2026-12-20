"""Inventory after a second read-only Kaggle session independently reread every pilot file."""
from phase09_gates_analysis import OUT,FIG,save,write,load,plot,plt
from phase09_expert import unique_split
import json
import math
import numpy as np


def results():
    compressed=load("compress/compression")
    assert len(compressed)==20
    stored={x["id"]:x for x in compressed}
    receipts=load("calibrated/checksums")
    reread={(r["id"],r["name"]):r for r in receipts}
    assert len(stored)==20 and len(reread)==len(receipts)==60
    manifest=json.loads((OUT/"compress/run.json").read_text())
    files={k for k in manifest["remote"] if k.startswith("blocks/")}
    roots=[]
    report=[]
    projection=[]
    for name in ("ledger","chain"):
        inv=json.loads((OUT/name/"inventory.json").read_text())
        meta={x["id"]:x for x in inv["episodes"]}
        sizes=load(name+"/sizes")
        trials={r["seed"]:r for r in load(name+"/trials") if r["policy"]!="off"}
        amounts=[]
        selected=[]
        for x in sizes:
            rec=stored[x["id"]]
            assert x["sha"]==rec["hash"] and rec["split"]==meta[x["id"]]["split"]
            archive_bytes=0
            for fn in ("index.json","payload.zst","views.jsonl","frames.parquet"):
                if rec[fn]:
                    files.remove("blocks/"+x["id"]+"/"+fn)
                    proof=reread.pop((x["id"],fn))
                    assert proof["sha256"]==rec[fn] and int(proof["bytes"])>=0
                    if fn in ("index.json","payload.zst"):
                        archive_bytes+=int(proof["bytes"])
            assert archive_bytes==int(rec["pack_C"])
            r=trials[x["seed"]]
            roots.append(dict(id=x["id"],scene=x["scene"],seed=int(x["seed"]),split=x["split"],source=name,
                sha256=x["sha"],bytes=int(x["size"]),frames=int(x["frames"]),physics=int(x["steps"]),
                complete=True,task_complete=int(r["complete"]),strict=int(r["strict_complete"]),
                remote="geekdele/so101-gates-"+name+"/"+("2" if name=="chain" else "1")+"/expert/"+x["id"]))
            values={k:int(v or 0) for k,v in x.items() if k in (
                "raw_A","rgb_bytes","physics_bytes","parquet_physics","depth_bytes","seg_bytes","seg_zstd",
                "plans_bytes","references","objects","steps","frames","rle_zstd","rgb_png","zstd","reconstruct_D")}
            values.update({k:int(rec[k]) for k in ("pack_C","source_B","rgb_ffv1")})
            amounts.append(values)
            if r["complete"]=="1":
                selected.append(values)
        total={k:sum(r[k] for r in amounts) for k in amounts[0]}
        report.append(dict(job=name,runs=len(amounts),successful=len(selected),**total,
                      saving_pct=100*(1-total["pack_C"]/total["source_B"])))
        for n in (100,600,1000,5000,10000):
            for t in (30,60,90):
                for key in ("raw_A","source_B","pack_C","reconstruct_D"):
                    # Mean observed bytes per simulated second of completed episodes, worst episode for packing.
                    unit=t*600*sum(x[key] for x in selected)/sum(x["steps"] for x in selected)
                    high=t*600*max(x[key]/x["steps"] for x in selected)
                    cap=math.floor(12e9/high)
                    projection.append(dict(job=name,sample=len(selected),method=key,seconds=t,n=n,
                                      GB=unit*n/1e9,max_rate_GB=high*n/1e9,per_block=cap,
                                      blocks=math.ceil(n/cap),admissible=int(key!="reconstruct_D")))
    assert not files and not reread
    unique_split(roots)
    save(OUT/"dataset_manifest.json",dict(schema="9u.1",episodes=roots,compressed="geekdele/so101-gates-compress/1/blocks",
         exact_source_reread=20,all_packed_arrays_checked=True,remote_packed_paths=len(receipts),
         remote_packed_reread=len(receipts),receipts="calibrated/checksums.csv",
         sources="manifest sha256 in ledger and chain sizes.csv, converted hashes in compress/compression.csv"))
    write(OUT/"storage_totals.csv",report)
    write(OUT/"storage_scale.csv",projection)
    print(report)
    print([(r["seconds"],r["GB"],r["blocks"]) for r in projection if r["job"]=="chain" and r["n"]==1000 and r["method"]=="pack_C"])
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    bx=np.arange(2)
    for i,(field,label,color) in enumerate([("source_B","NPZ, logs and manifest","#1c5375"),("pack_C","Indexed Zstd and logs","#08856c")]):
        vals=[r[field]/1.e6 for r in report]
        ax.bar_label(ax.bar(bx+(i-.5)*.32,vals,.32,label=label,color=color),fmt="%.2f",padding=4)
    ax.set_xticks(bx,["FSM pilot (2 / 10 completed)","T5 diagnostic (8 / 10 completed)"])
    ax.set_ylabel("Total size, MB")
    ax.set_ylim(0,360)
    ax.legend(frameon=False,loc="upper left")
    ax.set_title("9u  |  Verified lossless storage across two workloads",loc="left")
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(FIG/"storage_verified.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    results()
