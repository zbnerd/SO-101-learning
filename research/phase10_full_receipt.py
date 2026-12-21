"""Read-only, on Kaggle. Verify both full-stream resume slots against the saved exports."""
import json
from pathlib import Path
from hashlib import sha256
import torch
from phase10_rpl_receipt import digest,snapshot


def identity(x):
    return sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def inspect_run(cfg,root):
    vision=cfg["job"] in ("full-real","full-continue")
    p=json.loads((root/"progress.json").read_text())
    if not p["completed"] or digest(root/"progress.json")!=cfg["progress"]:
        raise ValueError("Different or incomplete saved version")
    if not vision:
        schedule=p["steps"]
        exports={name+"-final.pt":"networks."+name+"." for name in p["models"]}
    else:
        schedule=[p["steps"],p["val_steps"]]
        exports={"best.pt":"","final.pt":""}
        inv=json.loads((root/"inventory.json").read_text())
        hashes=[]
        for i,b in enumerate(inv["blocks"]):
            path=root/"labels"/f"pseudo-{i:03d}.npz"
            if (b!=json.loads(path.with_suffix(".json").read_text()) or b["block"]!=i
                    or path.stat().st_size!=b["size"] or digest(path)!=b["digest"]):
                raise ValueError(f"Corrupt label shard {i}")
            hashes.append(b["digest"])
        if len(hashes)!=289 or identity([cfg["config"],identity(hashes)])!=cfg["signature"]:
            raise ValueError("Mismatched masks")
    slots=[]
    for name in ("resume-0.pt","resume-1.pt"):
        ck=snapshot(root/name)
        cursor=[ck["step"],ck["validation_step"]]
        if (ck["schedule"]!=schedule or not all(0<=i<=n for i,n in zip(cursor,schedule))
                or cursor[1] and cursor[0]!=schedule[0] or ck["cursor"]!=cursor[0]
                or identity(ck["config"])!=cfg["config"] or ck["signature"]!=cfg["signature"]
                or ck["world_size"]!=2 or len(ck["rng"])!=2
                or any(len(v)!=4 or not v[0].numel() or not v[1].numel() for v in ck["rng"])):
            raise ValueError("Incompatible cursor, settings or RNG")
        state=ck["opt"]["state"]
        scheduler=ck["sched" if vision else "scheduler"]
        if (scheduler["last_epoch"]!=cursor[0] or not ck["scaler"]["scale"]>0
                or cursor[0] and not state or not all(torch.isfinite(x).all() for x in ck["net"].values())
                or any(not torch.isfinite(t).all() for entry in state.values()
                       for t in entry.values() if torch.is_tensor(t))):
            raise ValueError("Invalid training state")
        if name==p["path"]:
            if not ck["complete"] or cursor!=schedule or ck["rank_samples"]!=p["rank_samples"]:
                raise ValueError("Inconsistent final checkpoint")
            if cfg.get("recovery") and ck.get("recovery_sources")!=cfg["recovery"]:
                raise ValueError("Wrong resume code")
            for file,prefix in exports.items():
                export=snapshot(root/file)
                net={k[len(prefix):]:v for k,v in ck["net"].items() if k.startswith(prefix)}
                if (export["config"]!=ck["config"] or export["step"]!=cursor[0]
                        or export["epoch"]!=1 or not net or net.keys()!=export["net"].keys()
                        or any(not torch.equal(export["net"][key],v) for key,v in net.items())):
                    raise ValueError("Final weights do not match "+file)
                if cfg.get("recovery") and export.get("recovery_sources")!=cfg["recovery"]:
                    raise ValueError("Wrong export code")
                if not vision and (export["kind"]+"-final.pt"!=file or
                        any(not torch.equal(ck["net"][k],export["stats"][k]) for k in ("diff_mean","diff_sd"))):
                    raise ValueError("Action metadata mismatch")
        slots.append(dict(name=name,cursor=cursor,optimizer_states=len(state),samples=ck["rank_samples"],
                          scaler=ck["scaler"]["scale"],ranks=len(ck["rng"])))
    if p["path"] not in {r["name"] for r in slots}:
        raise ValueError("Missing final resume slot")
    names=["resume-0.pt","resume-1.pt",*exports]
    return dict(job=cfg["job"],version=cfg["version"],slots=slots,verified=True,optimizer_steps=0,
                torch=str(torch.__version__),sha256={name:digest(root/name) for name in names})


if __name__=="__main__":
    torch.set_num_threads(2)
    settings=json.loads(Path("rpl.json").read_text())
    folder="rpl_actions_real" if settings["job"] in ("actions-real","actions-guard") else "rpl_full_real"
    progress,=Path("/kaggle/input").rglob(folder+"/progress.json")
    result=inspect_run(settings,progress.parent)
    Path("/kaggle/working/full_receipt.json").write_text(json.dumps(result,indent=2))
