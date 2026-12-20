"""Recover the exact one-epoch records after a user Quick Save. Metrics only."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

from phase09_pair_audit import audit
from phase09_pair_collect import load, dump, write, OUT, FIG, source


def collect(root, diffusion, version):
    original,local=source(root/"job")
    saved,remote=source(root/"saved")
    assert local==remote and original["id"]==saved["id"]=="geekdele/so101-bc-act-4367-offline"
    assert saved["is_private"] and saved["enable_gpu"] and not saved["enable_internet"]
    assert saved["machine_shape"]=="NvidiaTeslaT4"
    assert sorted(x.removesuffix("/2") for x in original["kernel_sources"])==sorted(
        x.removesuffix("/2") for x in saved["kernel_sources"])
    folder=root/f"out{version}"
    files=(folder/"files.txt").read_text().splitlines()
    info=dict(kernel=original["id"],version=version,source_matches_v1=True,
              cells_sha256=sha256(json.dumps(remote).encode()).hexdigest(),
              image=saved["docker_image"],inputs=original["kernel_sources"],
              checkpoints=sorted(s for s in files if s.endswith(".pt")))
    for k in ("bc","act"):
        assert all(f"real_{k}_offline/real4367_{k}_{role}.pt" in files
                   for role in ("bin","resume","previous"))
        progress=load(folder/f"real_{k}_offline"/"progress.json")
        info[k]={key:progress[key] for key in ("torch","cuda","worker_peak_mib","saved_at","source_step")}
    out=root/"summary"
    audit(folder,version,diffusion,out)
    OUT.mkdir(exist_ok=True, parents=True)
    FIG.mkdir(exist_ok=True, parents=True)
    for ext in ("csv","json"):
        file=out/f"training.{ext}"
        (OUT/file.name).write_bytes(file.read_bytes())
    dump(OUT/"pair.json",info)
    with (out/"training.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    table=[]
    fig,axes=plt.subplots(3,1,figsize=(9,7),layout="constrained")
    for ax,kind,obj in zip(axes,("bc","act","diffusion"),("MSE","masked MAE","noise MSE")):
        if kind=="diffusion":
            blocks=[json.loads(s) for s in
                    (diffusion/"real_diffusion_offline/blocks.jsonl").read_text().splitlines()]
            assert len(blocks)==192 and blocks[0]["step"]==3349
            values=[(b["step"],b["frames"],b["loss"],b["mean"]) for b in blocks]
            table.extend(dict(model=kind,step=x,frames=y,block_loss=v,mean_loss=m) for x,y,v,m in values)
        else:
            values=[(int(r["step"]),int(r["frames"]),float(r["block_loss"]),float(r["mean_loss"]))
                    for r in rows if r["model"]==kind]
        x,y,v,m=zip(*values)
        ax.plot(x,v,color="#007768",lw=1.1,label="Block")
        ax.plot(x,m,color="#203363",lw=1.7,label="Cumulative")
        ax.set(title=f"{kind.upper()} / {obj}",xlim=(0,9800),ylabel="Train loss")
        if kind=="diffusion":
            ax.axvspan(0,3316,color="#dedede",alpha=.6)
            ax.text(.17,.5,"Earlier sessions",ha="center",transform=ax.transAxes)
        ax.grid(alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(ncol=2,fontsize=8)
        j=len(values)-49
        first=(m[j+48]*y[j+48]-m[j]*y[j])/(y[j+48]-y[j])
        print(kind,"last 48 blocks",round(first,7))
    axes[-1].set(xlabel="Optimizer update")
    fig.savefig(FIG/"curves.png",dpi=150)
    plt.close(fig)
    write(OUT/"diffusion_suffix.csv",table)


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
