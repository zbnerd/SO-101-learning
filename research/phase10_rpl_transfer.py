"""Same binary destination task on MuJoCo RGB and SO-101 overhead RGB."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import phase10_rpl_bin as real
import phase10_rpl_vision as base
from phase10_rpl_bin import collate,forward,score,report

STAGES={"B":("real",None),"A":("sim",None),"C":("sim","B"),"D":("real","A"),"E":("mixed",None),"G":("real","C")}
CFG={}


def configure(cfg):
    if cfg["stage"] not in STAGES or cfg["kind"]!="bin_"+cfg["stage"]:
        raise ValueError("Unsupported mode")
    CFG.clear()
    CFG.update(cfg)


def model():
    net=real.model()
    _,parent=STAGES[CFG["stage"]]
    if parent:
        path=Path("/kaggle/working")/("rpl_bin_"+parent)/"final.pt"
        if real.hashfile(path)!=CFG["init_sha256"]:
            raise ValueError("Parent checkpoint changed")
        source=torch.load(path,map_location="cpu",weights_only=True)
        c=source["config"]
        assert c["stage"]==parent and source["epoch"]==CFG["epochs"]
        assert all(c[k]==CFG[k] for k in ("sim","real","seed","sources"))
        net.load_state_dict(source["net"],strict=True)
    return net


def shrink(image,mask):
    x=cv2.resize(image,(128,96),interpolation=cv2.INTER_AREA)
    y=cv2.resize(mask.astype(np.uint8),(128,96),interpolation=cv2.INTER_NEAREST).astype(bool)
    return x,y


def data(expected):
    key,_=STAGES[CFG["stage"]]
    assert expected==CFG[key]
    if key=="real":
        return real.data(expected)
    sim=synthetic(CFG["sim"])
    if key=="sim":
        return sim
    return combine(sim,real.data(CFG["real"]))


def combine(sim,physical):
    return [x+y for x,y in zip(sim,physical,strict=True)]


def synthetic(expected):
    root,rows=base.read_index(expected)
    def load(row):
        x,ids,_,masks=base.sample(root,row)
        index=(ids==1)|(ids==2)
        assert index.sum()==1
        return real.sample(*shrink(x.numpy(),masks[index][0].numpy()))
    with ThreadPoolExecutor(4) as pool:
        items=list(pool.map(load,rows))
    return [[item for item,row in zip(items,rows) if row["split"]==key] for key in ("train","validation")]
