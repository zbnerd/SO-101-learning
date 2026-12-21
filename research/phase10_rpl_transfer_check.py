"""Read-only interface check for the two sources, prior to manual DDP training."""
from pathlib import Path
import json
import torch
import phase10_rpl_transfer as api

cfg=json.loads(Path("rpl.json").read_text())
torch.set_num_threads(2)
torch.manual_seed(cfg["seed"])
out={}
for key,stage in (("real","B"),("sim","A"),("mixed","E")):
    api.configure(dict(cfg,stage=stage,kind="bin_"+stage))
    if key=="mixed":
        train,val=api.combine(sim,physical)
    else:
        train,val=api.data(cfg[key])
        if key=="sim":
            sim=train,val
        else:
            physical=train,val
    assert (len(train),len(val))==tuple(cfg["counts"][key])
    model=api.model().eval()
    if key=="real":
        state=model.state_dict()
    else:
        model.load_state_dict(state,strict=True)
    with torch.no_grad():
        for items in (train,val):
            b=api.collate(items[:2]+items[-2:])
            assert b["img"].shape==(4,3,96,128) and b["masks"].shape==(4,96,128)
            loss,parts,p=api.forward(model,b)
            assert torch.isfinite(loss) and len(parts)==4
            assert api.report(api.score(b,p))["plastic_bin"]["instances"]==4
        out[key]=dict(index=cfg[key],train=len(train),validation=len(val),loss_io=parts.tolist())
report=dict(verified=True,optimizer_steps=0,io=out,sources=cfg["sources"],torch=str(torch.__version__))
Path("/kaggle/working/transfer.json").write_text(json.dumps(report,indent=2))
print(report,flush=True)
