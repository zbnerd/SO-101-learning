"""One real overhead destination per retained image. No simulator or unlabelled negatives."""
from hashlib import sha256
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import phase10_rpl_vision as vision
from phase10_rpl_vision import collate,forward

NAMES=("plastic_bin",)
FILE="real_bin.npz"


def model():
    return vision.model(NAMES)


def score(batch,pred):
    return vision.score(batch,pred,NAMES)


def report(rows):
    return vision.report(rows,NAMES)


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sample(image,mask):
    y,x=np.nonzero(mask)
    if not len(x):
        raise ValueError("No labelled destination")
    edges=np.array([[x.min(),y.min()],[x.max()+1,y.max()+1]],np.float32)
    box=np.r_[edges.mean(axis=0),edges[1]-edges[0]]/np.array([128,96,128,96],np.float32)
    return (torch.from_numpy(image),torch.tensor([0]),torch.from_numpy(box[None]),torch.from_numpy(mask[None]))


def data(expected,path=None):
    if path is None:
        path,=Path("/kaggle/input").rglob(FILE)
    if hashfile(path)!=expected:
        raise ValueError("Unexpected real data archive")
    seen=set()
    episodes=set()
    sets=[]
    with np.load(path,allow_pickle=False) as z:
        for split in ("train","validation"):
            images,masks,meta=[z[split+"_"+k] for k in ("rgb","mask","meta")]
            n=len(images)
            assert n>0 and n%2==0 and images.shape==(n,96,128,3) and images.dtype==np.uint8
            assert masks.shape==(n,96,128) and masks.dtype==bool and np.all(masks.any(axis=(1,2)))
            assert meta.shape==(n,4) and np.all(meta[:,2]==0)
            hashes={sha256(i).digest() for i in images}
            eps=set(meta[:,0])
            if len(hashes)!=n or hashes & seen or eps & episodes:
                raise ValueError("Duplicate RGB or overlapping episodes")
            seen.update(hashes)
            episodes.update(eps)
            sets.append([sample(i,m) for i,m in zip(images,masks,strict=True)])
    return sets


def verify(path):
    import phase05_yolo_check as pin
    torch.set_num_threads(2)
    torch.manual_seed(803)
    index=hashfile(path)
    train,val=data(index,path)
    net=model().eval()
    with torch.no_grad():
        for items in (train,val):
            batch=collate(items[:4])
            loss,parts,pred=forward(net,batch)
            assert torch.isfinite(loss).item() and len(parts)==4
            metrics=report(score(batch,pred))
            assert metrics[NAMES[0]]["instances"]==len(items[:4])
    return dict(index=index,verified=True,train=len(train),validation=len(val),bytes=path.stat().st_size,
                torch=str(torch.__version__),wheel=pin.VERSION,nparams=sum(p.numel() for p in net.parameters()),
                loss_io=parts.tolist(),optimizer_steps=0,classes=NAMES)
