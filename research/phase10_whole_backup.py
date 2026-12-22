"""Kaggle CPU only. Verify both recovered Whole-Mix checkpoints without optimizer steps."""
import json
from pathlib import Path
from hashlib import sha256
import math
import torch
from phase10_rpl_receipt import digest,snapshot
from phase10_rpl_bin import model


def inspect_slot(path,expected,signature,net):
    assert digest(path)==expected
    ck=snapshot(path)
    cfg=ck["config"]
    assert sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()==signature==ck["signature"]
    assert ck["world_size"]==len(ck["rng"])==2 and not ck["complete"]
    assert all(len(r)==4 and r[0].numel() and r[1].numel() for r in ck["rng"])
    step=ck["step"]
    assert ck["cursor"]==ck["sched"]["last_epoch"]==step and 0<step<74159
    assert ck["schedule"]==[74160,3923] and ck["validation_step"]==0 and not any(ck["validation"])
    assert ck["rank_samples"]==[step*32]*2 and cfg["batch"]==64
    assert len(ck["totals"])==5 and all(map(math.isfinite,ck["totals"]))
    net.load_state_dict(ck["net"],strict=True)
    assert all(torch.isfinite(t).all() for t in ck["net"].values())
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,74160,eta_min=cfg["lr"]/20)
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    assert sched.last_epoch==step and sched.get_last_lr()==[opt.param_groups[0]["lr"]]
    assert 0<ck["scaler"]["scale"]<math.inf and opt.state
    for param,state in opt.state.items():
        for key in ("exp_avg","exp_avg_sq"):
            assert state[key].shape==param.shape
        assert all(torch.isfinite(t).all() for t in state.values() if torch.is_tensor(t))
    return dict(file=path.name,step=step,sha256=expected,bytes=path.stat().st_size,
                rank_samples=ck["rank_samples"],lr=opt.param_groups[0]["lr"],scale=ck["scaler"]["scale"],
                mean_loss=ck["totals"][0]/sum(ck["rank_samples"]),retries=ck["fp32_retries"],
                optimizer_states=len(opt.state),rng_ranks=len(ck["rng"]))


if __name__=="__main__":
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    net=model()
    slots=[]
    for name,h in cfg["files"].items():
        path,=[p for p in Path("/kaggle/input").rglob(name) if digest(p)==h]
        slots.append(inspect_slot(path,h,cfg["signature"],net))
    slots.sort(key=lambda r:r["step"])
    assert [r["step"] for r in slots]==[45200,45400]
    result=dict(verified=True,slots=slots,signature=cfg["signature"],torch=str(torch.__version__),
                optimizer_steps=0,commands=0,config=cfg)
    Path("/kaggle/working/backup.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(slots)
