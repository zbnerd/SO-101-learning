"""Audit the metadata and small progress files of a user-saved GPU version only."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from phase09_adapt_archive import source
from phase09_gates_cpu import write
from phase10_rpl_notebook import OUT,FIG,digest,load,save


def validate(p,steps,epochs):
    total=steps*epochs
    if not (p["completed"] and p["total"]==p["step"]==total and p["cursor"]==0
            and p["epoch"]==len(p["history"])==epochs):
        raise ValueError("Partial version. Keep the latest resume files.")
    for i,r in enumerate(p["history"],1):
        if r["step"]!=i*steps or r["epoch"]!=i:
            raise ValueError("Step or epoch mismatch")
        scalars=[r[k] for k in ("mean_train_loss","validation_loss","sum")]
        if not np.isfinite(scalars).all():
            raise ValueError("Nonfinite curve")


def audit(job,version,src,folder):
    from phase09_pitch_plots import plt,save as plot,BLUE,ORANGE
    meta,cells=source(src)
    expected=load(OUT/job/"run.json")
    if not (meta["is_private"] and meta["id"]==expected["id"] and
            sha256(json.dumps(cells).encode()).hexdigest()==expected["source"]):
        raise ValueError("Review saved source differences before attributing metrics")
    if job=="sim2real":
        domain={"B":"real","A":"sim","C":"sim","D":"real","E":"mixed","G":"real"}
        counts=load(OUT/"transfer-check/transfer.json")["io"]
        modes=["bin_"+tag for tag in domain]
    else:
        modes=["seg"] if job=="seg" else list(load(OUT/"paths/paths.json")["models"])
    target=OUT/f"{job}-v{version}"
    if target.exists():
        raise FileExistsError(target)
    inventory=(folder/"files.txt").read_text().splitlines()
    rows=[]
    info=[]
    fig,axes=plt.subplots(1 if job=="seg" else 2,1 if job=="seg" else 3,
                          figsize=(7,4) if job=="seg" else (12,6),squeeze=False,layout="constrained")
    for ax,k in zip(axes.flat,modes,strict=True):
        prefix="rpl_"+k+"/"
        path=folder/(prefix+"progress.json")
        p=load(path)
        if job=="sim2real":
            steps=(counts[domain[k[-1]]]["train"]+15)//16
            validate(p,steps,6)
            if not all(prefix+x in inventory for x in ("final.pt","resume-0.pt","resume-1.pt")):
                raise ValueError("Missing final or rotating checkpoint "+k)
            if not all(np.isfinite(r["metrics"]["plastic_bin"]["mask_ap"]) for r in p["history"]):
                raise ValueError("Missing finite bin metrics")
        else:
            validate(p,36 if job=="seg" else 28,24 if job=="seg" else 16)
        if not all(prefix+x in inventory for x in ("progress.json","best.pt",Path(p["saved"]).name)):
            raise ValueError("Missing saved artifacts for "+k)
        for r in p["history"]:
            row=dict(model=k,step=r["step"],epoch=r["epoch"],train=r["mean_train_loss"],validation=r["validation_loss"])
            for metric,v in r["metrics"].items():
                if isinstance(v,dict):
                    row.update({metric+"_"+name:x for name,x in v.items()})
                else:
                    row[metric]=v
            rows.append(row)
        info.append(dict(model=k,progress=digest(path),steps=p["step"],resume=Path(p["saved"]).name))
        for field,c,label in (("mean_train_loss",BLUE,"Train"),("validation_loss",ORANGE,"Validation")):
            if k.startswith("diffusion") and field=="mean_train_loss":
                continue  # Noise MSE and sampled trajectory MAE are not comparable.
            ax.plot([r["epoch"] for r in p["history"]],[r[field] for r in p["history"]],color=c,label=label)
        ax.set_title(k)
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False)
    write(target/"curve.csv",rows)
    save(target/"saved.json",dict(version=version,id=meta["id"],inventory=digest(folder/"files.txt"),
                                   metrics=info,weight_reload_verified=False))
    plot(fig,FIG/target.name)


if __name__=="__main__":
    job,version,src,folder=sys.argv[1:]
    if job not in {"seg","routes","sim2real"} or int(version)<2:
        raise ValueError("Use a saved training version")
    audit(job,int(version),Path(src),Path(folder))
