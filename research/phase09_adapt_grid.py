"""Verify a saved 9r GPU grid against the submitted code and original CPU splits."""
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_archive import FIG, OUT, digest, read, source
from phase09_adapt_design import SIZES
from phase09_adapt_eligibility import scope
from phase09_domain_report import write

VERSION = "geekdele/so101-phase09-adapt-progress/2"
CARD = "e88d326235283f0b4a1488ea71bf314770cd72d9804156c7cb3a18caea41cc9f"
CELLS = "c8daaed0ed97d53992848eed34ed4ef2247c2c956ab85325884bd7fb19e85027"


def verify_doc(doc, saved):
    assert dict(saved, rollout=doc["rollout"]) == doc and "rollout" not in saved
    assert doc["splits"] == json.loads((OUT/"prefix.json").read_text())["split"]
    assert len(scope(doc)) == 22
    assert len({r["sha256"] for r in doc["runs"]}) == 40
    for r in doc["runs"]:
        assert r["points"] == 11053
        assert [x["step"] for x in r["curve"]] == list(range(100,801,100))
        assert r["tp"] + r["fn"] == 572
        assert r["fp"] + r["tn"] == 10468
        assert np.isclose(r["close_f1"], 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]))
        assert np.isclose(r["false_close"], r["fp"]/10468)
        assert (r["copied"] == 0) == (r["mode"] == "scratch")


def collect(base):
    folder = base/"gpuout"
    meta, _ = source(base/"gpusrc")
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["id"]+"/2" == VERSION
    book = json.loads((base/"gpusrc"/meta["code_file"]).read_text())
    cells = [(c["cell_type"], "".join(c["source"]).replace("\r\n","\n").rstrip())
             for c in book["cells"]]
    assert digest(json.dumps(cells).encode()) == CELLS
    path = folder/"adapt_gpu.json"
    assert digest(path.read_bytes()) == CARD
    doc = json.loads(path.read_text())
    verify_doc(doc, json.loads((folder/"progress.json").read_text()))
    names = set((folder/"files.txt").read_text().split())
    for suffix in (".pt", "_curve.json"):
        assert {r["name"]+suffix for r in doc["runs"]} == {n for n in names if n.endswith(suffix)}
    results, curves, ranks = [], [], []
    for r in doc["runs"]:
        assert r["curve"] == json.loads((folder/(r["name"]+"_curve.json")).read_text())
        results.append({k:v for k,v in r.items() if k not in ("curve","workers")})
        curves.extend(dict(name=r["name"], **x) for x in r["curve"])
        ranks.extend(dict(name=r["name"], **w) for w in r["workers"])
    write(OUT, "grid_scores.csv", results)
    write(OUT, "grid_curves.csv", curves)
    write(OUT, "grid_workers.csv", ranks)
    info = {k:v for k,v in doc.items() if k not in ("runs","splits","rollout")}
    info.update(version=VERSION, card=CARD, cells=CELLS, image=meta["docker_image"],
                inputs=sorted(meta["kernel_sources"]), split_ref="prefix.json",
                rollout=[r["name"] for r in doc["rollout"]],
                training_s=sum(r["seconds"] for r in results),
                outputs={name:digest((OUT/name).read_bytes()) for name in
                         ("grid_scores.csv","grid_curves.csv","grid_workers.csv")})
    (OUT/"grid.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(info["rollout"], info["training_s"], info["elapsed_s"])


def summarize():
    scores = read(OUT/"grid_scores.csv")
    rows = []
    for kind in ("bc","act","diffusion"):
        for n in (SIZES if kind=="bc" else (17,)):
            subset = [r for r in scores if r["kind"]==kind and int(r["size"])==n]
            for key in ("rmse_deg","mae_deg","jaw_deg","close_f1","false_close","ms","seconds"):
                a,b = [{x["seed"]:float(x[key]) for x in subset if (x["mode"]=="scratch")==m}
                       for m in (True,False)]
                assert a.keys()==b.keys() and len(a)==(3 if kind=="bc" else 1)
                delta = [b[s]-v for s,v in a.items()]
                half = 4.30265273*stdev(delta)/np.sqrt(3) if len(delta)==3 else None
                rows.append(dict(kind=kind,size=n,metric=key,seeds=len(delta),scratch=mean(a.values()),
                                 transfer=mean(b.values()),difference=mean(delta),
                                 sd=stdev(delta) if half is not None else None,
                                 low=mean(delta)-half if half is not None else None,
                                 high=mean(delta)+half if half is not None else None))
    write(OUT,"grid_differences.csv",rows)
    fig, axes = plt.subplots(1, 3, figsize=(12,4), layout="constrained")
    for ax,(metric,title) in zip(axes, (("rmse_deg","Joint RMSE (°)"), ("close_f1","Closure F1"),
                                        ("false_close","False closure rate"))):
        for key,label,color in (("scratch","Random initialization","#3963a6"),
                                ("transfer","Real vision encoder","#008469")):
            m = [r[key] for r in rows if r["kind"]=="bc" and r["metric"]==metric]
            for s in (43,47,53):
                ys = [float(r[metric]) for r in scores if r["kind"]=="bc" and int(r["seed"])==s
                      and (r["mode"]=="scratch")== (key=="scratch")]
                ax.plot(range(6),ys,color=color,alpha=.22,lw=1)
            ax.plot(range(6),m,color=color,marker="o",label=label)
        ax.set(title=title, xlabel="Synthetic demonstrations",xticks=range(6),xticklabels=SIZES)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("BC validation  /  800 updates per model  /  3 seeds and mean",fontweight="bold")
    fig.savefig(FIG/"grid.png",dpi=145)
    plt.close(fig)

    curves = read(OUT/"grid_curves.csv")
    fig, axes = plt.subplots(2,3, figsize=(11,5.6), layout="constrained", sharex=True)
    for col,k in enumerate(("bc","act","diffusion")):
        for mode,color in (("scratch","#3963a6"),("vision" if k=="bc" else "full","#008469")):
            part = [r for r in curves if r["name"]==f"{k}_{mode}_17_43"]
            for ax,field in zip(axes[:,col],("train_deg","val_deg")):
                ax.plot([int(x["step"]) for x in part],[float(x[field]) for x in part],
                        label=mode, color=color, marker=".", lw=1.8)
                ax.grid(axis="y",alpha=.2)
                ax.spines[["top","right"]].set_visible(False)
                ax.set_ylim(bottom=0)
            axes[0,col].set_title(k.upper() if col<2 else k.title())
            axes[0,col].legend(frameon=False,fontsize=8)
            axes[1,col].set_xlabel("AdamW updates")
    axes[0,0].set_ylabel("Train sample RMSE (°)")
    axes[1,0].set_ylabel("Validation sample RMSE (°)")
    fig.suptitle("17 demonstrations  /  seed 43  /  sampled learning curves", fontweight="bold")
    fig.savefig(FIG/"grid_learning.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv)>1:
        collect(Path(sys.argv[1]))
    summarize()
