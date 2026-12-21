"""Read-only CPU test of pinned RGB labels and model IO. No optimizer, no updates."""
from pathlib import Path
import json
import csv
import time
import numpy as np
import torch
import phase10_rpl_vision as vision
import phase05_yolo_check as pin


def check():
    torch.set_num_threads(2)
    config=json.loads(Path("rpl.json").read_text())
    torch.manual_seed(config["seed"])
    index=config["index"]
    start=time.monotonic()
    train,val=vision.data(index)
    assert (len(train),len(val))==(576,144)
    print("Verified sensor/teacher 720 pairs",flush=True)
    model=vision.model().eval()
    with torch.no_grad():
        batch=vision.collate(val[:4])
        loss,parts,pred=vision.forward(model,batch)
        assert torch.isfinite(loss).item() and len(parts)==4
        score=vision.report(vision.score(batch,pred))
    n=sum(v.numel() for v in model.parameters())
    root,items=vision.read_index(index)
    info=dict(verified=True,pairs=720,files=1440,index=index,train=len(train),validation=len(val),
              bytes=sum(x.stat().st_size for x in root.rglob("*.npz")),nparams=n,torch=str(torch.__version__),
              wheel=pin.VERSION,loss_io=parts.tolist(),optimizer_steps=0,seconds=time.monotonic()-start)
    Path("/kaggle/working/verified.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=="__main__":
    check()
