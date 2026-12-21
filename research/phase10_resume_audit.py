"""Read-only Kaggle audit for the partial Full-Real v2 output. No optimization."""
from hashlib import sha256
from pathlib import Path
import json
import math
import torch
from phase10_rpl_receipt import digest,snapshot


def identity(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def check(root,cfg):
    progress=root/"progress.json"
    assert digest(progress)==cfg["progress"]
    p=json.loads(progress.read_text())
    inv=json.loads((root/"inventory.json").read_text())
    assert inv["test"]==0 and len(inv["blocks"])==289
    assert inv["used"]==[p["train"],p["val_n"]]
    assert p["step"]==p["saved"]==16200 and not p["completed"]
    assert p["rank_samples"]==[129600,129600]
    hashes=[]
    for i,b in enumerate(inv["blocks"]):
        path=root/"labels"/f"pseudo-{i:03d}.npz"
        assert b==json.loads(path.with_suffix(".json").read_text())
        assert i==b["block"] and path.stat().st_size==b["size"]
        assert b["signature"]==cfg["config"] and digest(path)==b["digest"]
        hashes.append(b["digest"])
    assert identity([cfg["config"],identity(hashes)])==cfg["signature"]==p["signature"]
    result=[]
    for slot,step in enumerate((16000,16200)):
        f=root/f"resume-{slot}.pt"
        ck=snapshot(f)
        assert ck["signature"]==p["signature"] and identity(ck["config"])==cfg["config"]
        assert ck["inventory"]==identity(hashes) and ck["schedule"]==[p["steps"],p["val_steps"]]
        assert ck["cursor"]==ck["step"]==ck["sched"]["last_epoch"]==step
        assert ck["rank_samples"]==[step*8]*2 and ck["validation_step"]==0 and not ck["complete"]
        assert ck["world_size"]==len(ck["rng"])==2 and all(len(r)==4 and r[0].numel() and r[1].numel() for r in ck["rng"])
        assert ck["opt"]["state"] and ck["net"] and all(torch.isfinite(x).all() for x in ck["net"].values())
        assert all(torch.isfinite(x).all() for s in ck["opt"]["state"].values() for x in s.values() if torch.is_tensor(x))
        scale=ck["scaler"]["scale"]
        assert 0<scale<math.inf
        result.append(dict(file=f.name,step=step,sha256=digest(f),scale=scale,states=len(ck["opt"]["state"]),
                           rng_ranks=len(ck["rng"]),size=f.stat().st_size,lr=ck["opt"]["param_groups"][0]["lr"]))
    return dict(signature=p["signature"],slots=result,blocks=len(hashes),torch=str(torch.__version__),
                verified=True,optimizer_steps=0)


if __name__=="__main__":
    torch.set_num_threads(2)
    config=json.loads(Path("rpl.json").read_text())
    progress,=Path("/kaggle/input").rglob("rpl_full_real/progress.json")
    result=check(progress.parent,config)
    Path("/kaggle/working/audit.json").write_text(json.dumps(result,indent=2))
    print(result)
