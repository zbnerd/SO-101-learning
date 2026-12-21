"""Private read-only check of final, best and both rotating snapshots from a manual GPU run."""
from hashlib import sha256
import hashlib
import json
from pathlib import Path
import torch

ROOT=Path("/kaggle/input")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def snapshot(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def verify(row):
    path,=ROOT.rglob("rpl_"+row["model"]+"/progress.json")
    assert digest(path)==row["progress"]
    p=json.loads(path.read_text())
    assert p["completed"] and p["step"]==p["total"]==row["steps"] and p["epoch"]==6
    folder=path.parent
    best,final=[snapshot(folder/name) for name in ("best.pt","final.pt")]
    cfg=final["config"]
    assert cfg["kind"]==row["model"] and final["step"]==p["step"] and best["config"]==cfg
    scores=[x["metrics"]["plastic_bin"]["mask_ap"] for x in p["history"]]
    assert best["epoch"]==scores.index(max(scores))+1 and final["epoch"]==6
    tag=sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    slots=[]
    for i in range(2):
        name=f"resume-{i}.pt"
        ck=snapshot(folder/name)
        assert ck["config"]==cfg and ck["signature"]==tag
        assert ck["step"]==ck["epoch"]*(row["steps"]//6)+ck["cursor"]
        assert ck["opt"]["state"] and ck["sched"]["last_epoch"]==ck["epoch"] and ck["scaler"]["scale"]>0
        assert len(ck["rng"])==2 and all(len(r)==4 and r[0].numel() and r[1].numel() for r in ck["rng"])
        assert all(torch.isfinite(v).all() for v in ck["net"].values())
        if name==row["resume"]:
            assert ck["epoch"]==6 and ck["cursor"]==0 and ck["step"]==row["steps"]
            assert ck["net"].keys()==final["net"].keys()
            assert all(torch.equal(t,final["net"][k]) for k,t in ck["net"].items())
        slots.append(dict(name=name,step=ck["step"],cursor=ck["cursor"],epoch=ck["epoch"],
                          scaler=ck["scaler"]["scale"],optimizer_states=len(ck["opt"]["state"]),rng_ranks=len(ck["rng"])))
    log=(folder/"train.log").read_text(errors="replace")
    files=("resume-0.pt","resume-1.pt","best.pt","final.pt")
    return dict(model=row["model"],best_epoch=best["epoch"],final_epoch=6,slots=slots,
                t4_mentions=log.count("Tesla T4"),ddp="DDP World Size 2" in log,
                bytes=sum((folder/x).stat().st_size for x in files),files={x:digest(folder/x) for x in files})


if __name__=="__main__":
    torch.set_num_threads(2)
    cfg=json.loads(Path("rpl.json").read_text())
    rows=[verify(r) for r in cfg["metrics"]]
    assert len(rows)==6
    result=dict(version=cfg["version"],models=rows,torch=str(torch.__version__),optimizer_steps=0,verified=True)
    Path("/kaggle/working/receipt.json").write_text(json.dumps(result,indent=2))
    print("Verified checkpoints",len(rows)*4)
