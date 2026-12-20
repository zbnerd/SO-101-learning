"""Verify saved 9r-g metrics only. No network, GPU model downloads or inference."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from phase09_pair_notebook import HERE, MODULES, SLUG
from phase09_vault_report import read, session

VAULT = HERE.parent/"results/phase09-vault-v1"
MODELS = ("bc","act","diffusion")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage(path):
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    check(len(rows)==4367,"Missing episodes")
    views = Counter()
    for i,r in enumerate(rows):
        ep,passes,n,pair,top,wrist = (int(r[k]) for k in
                        ("episode","passes","frames","both_views","overhead","wrist"))
        check(ep==i and passes==1 and n>0,"Duplicate or missing visit")
        check(top in (0,n) and wrist in (0,n) and pair==min(top,wrist),"View mask")
        views[bool(top)+bool(wrist)] += n
    check([views[i] for i in range(3)]==[3012,2757,2460174],"Frame coverage changed")
    return digest(path)


def inspect(root, name, files, contract):
    folder = root/f"real_{name}_offline"
    file_prefix = folder.name+"/real4367_"+name+"_"
    check(all(file_prefix+role+".pt" in files for role in ("resume","bin")), "Missing weights")
    p = json.loads((folder/"progress.json").read_text())
    check((p["model"],p["completed_epochs"],p["step"],p["unique_episodes"],p["unique_frames"],
           p["consumed_frames"],p["rank_samples"])==
          (name,1,9793,4367,2465943,2465943,[1235450,1230493]),"Incomplete or mismatched epoch")
    reference = json.loads((VAULT/"offline.json").read_text())["training"]
    for key in ("paired_frames","single_view_frames","joint_only_frames","paired_episodes",
                "single_view_episodes","joint_only_episodes"):
        check(p[key]==reference[key],key)
    spec = p.get("spec",p)
    check(spec["revision"]==reference["revision"] and spec["seed"]==43,"Source or seed changed")
    record = dict(coverage_sha256=coverage(folder/"coverage.csv"),
                  alignment_sha256=hashlib.sha256(json.dumps(json.loads((folder/"alignment.json").read_text()),sort_keys=True).encode()).hexdigest(),loss=p["mean_loss"],
                  step=p["step"],rank_samples=p["rank_samples"])
    if name=="diffusion":
        check(math.isclose(p["mean_loss"],reference["epoch_loss"][0]["loss"]),"Wrong Diffusion v2")
        return record,[]
    manifest = json.loads((folder/"verified.json").read_text())
    check([manifest[k] for k in ("kind","step","epoch","frames","episodes")]==
          [name,9793,1,2465943,4367],"Export missing")
    check(spec["kind"]==name and spec["epochs"]==1 and spec["batch"]==256
          and spec["world_size"]==2 and spec["source"]["cache"]==contract["entries"],"Wrong setup")
    expected = {"phase09_"+m:digest(HERE/("phase09_"+m)) for m in MODULES if m.endswith(".py")}
    check(spec["source"]["code"]==expected,"Trainer changed")
    record.update(objective=spec["objective"],export=manifest)
    blocks = read(folder/"blocks.jsonl")
    check(len(blocks)==289,"Missing blocks")
    start = step = 0
    total, curve = 0.,[]
    for row in blocks:
        count = row["frames"]-start
        check(count>0 and row["step"]==step+(count+255)//256,"Block cursor mismatch")
        check(len(row["metrics"])==2 and sum(m["samples"] for m in row["metrics"])==row["frames"],
              "Rank counters")
        total += count*row["loss"]
        check(len(row["axis_loss"])==6 and math.isclose(mean(row["axis_loss"]),row["loss"])
              and math.isclose(total/row["frames"],row["mean"]),"Inconsistent training loss")
        step,start=row["step"],row["frames"]
        curve.append(dict(model=name,step=step,frames=start,block_loss=row["loss"],
                          mean_loss=row["mean"],wrist_roll=row["axis_loss"][4],jaw=row["axis_loss"][5]))
    check(step==9793 and start==2465943 and math.isclose(total/start,p["mean_loss"]),"Loss mismatch")
    # The final session may only have re-exported an already finished model.
    if p["source_step"]<step:
        record["last_session"] = session(folder)
    return record,curve


def audit(root, version, diffusion, out):
    check(version>=2,"The submitted v1 did not run")
    contract=json.loads((VAULT/"contract.json").read_text())
    # files.txt stores exact remote paths from the versioned API. Weights stay on Kaggle.
    summary = {"pair":f"geekdele/{SLUG}/{version}","diffusion":"geekdele/so101-diffusion-4367-offline/2"}
    records, curves = {}, []
    for name in MODELS:
        src = diffusion if name=="diffusion" else root
        files=set((src/"files.txt").read_text().splitlines())
        records[name], curve = inspect(src,name,files,contract)
        curves.extend(curve)
    for key in ("coverage_sha256","alignment_sha256"):
        check(len({r[key] for r in records.values()})==1,"Model data mismatch "+key)
    out.mkdir(exist_ok=True,parents=True)
    with (out/"training.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(curves[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(curves)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(9,6),layout="constrained")
    for ax,kind in zip(axes,MODELS[:2]):
        rows=[v for v in curves if v["model"]==kind]
        for col,color in (("block_loss","#008477"),("mean_loss","#213f68")):
            ax.plot([v["step"] for v in rows],[v[col] for v in rows],color=color,label=col)
        ax.set(title=kind.upper()+" / "+records[kind]["objective"],xlabel="Step",ylabel="Training loss")
        ax.legend()
    fig.savefig(out/"curves.png",dpi=140)
    plt.close(fig)
    summary["models"]=records
    (out/"training.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("version",type=int)
    parser.add_argument("diffusion",type=Path)
    parser.add_argument("out",type=Path)
    audit(**vars(parser.parse_args()))
