"""Private RGB instance segmentation. Sensor and teacher files are bound by an immutable index."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import csv
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

INPUT=Path("/kaggle/input")
NAMES=("block","round_bin","square_bin","arm","gripper","obstacle")
WEIGHT="55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"


def filehash(path):
    return sha256(path.read_bytes()).hexdigest()


def model(names=NAMES):
    import phase05_yolo_check as pin
    from copy import deepcopy
    pt,=[p for p in INPUT.rglob("yolo11n-seg.pt") if filehash(p)==WEIGHT]
    source=pin.load_model(pt,"cpu").model
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.cfg import get_cfg
    net=SegmentationModel(deepcopy(source.yaml),ch=3,nc=len(names),verbose=False)
    net.load(source,verbose=False)
    net.args=get_cfg()
    net.args.overlap_mask=False
    net.names=dict(enumerate(names))
    for name,p in net.named_parameters():
        p.requires_grad_(".dfl." not in name)
    return net


def read_index(expected):
    path,=[p for p in INPUT.rglob("masks.csv") if filehash(p)==expected]
    root=path.parent/"rpl_masks"
    rows=list(csv.DictReader(path.open()))
    if len(rows)!=720 or not root.is_dir():
        raise ValueError("Unverified labels")
    for key in ("seed","scene","uid","sensor"):
        groups=[{r[key] for r in rows if r["split"]==s} for s in ("train","validation")]
        if not all(groups) or groups[0]&groups[1]:
            raise ValueError("Split collision "+key)
    if len(set(x["uid"] for x in rows))!=len(rows):
        raise ValueError("Duplicate view")
    return root,rows


def sample(root,row):
    from io import BytesIO
    def read(kind):
        b=(root/kind/(row["uid"]+".npz")).read_bytes()
        if sha256(b).hexdigest()!=row[kind]:
            raise ValueError(row["uid"])
        return np.load(BytesIO(b),allow_pickle=False)
    with read("sensor") as a,read("teacher") as b:
        x=a["rgb"]
        y=b["masks"]
        if tuple(b["classes"])!=NAMES or x.shape!=(192,256,3) or x.dtype!=np.uint8 or y.shape!=(6,192,256) or y.dtype!=bool:
            raise ValueError("RGB/mask schema")
        ids=np.flatnonzero(y.any(axis=(1,2)))
        boxes=b["boxes"][ids].astype(np.float32)
        if not len(ids) or np.any(boxes[:,2:]<=boxes[:,:2]):
            raise ValueError("Invalid annotation")
        center=(boxes[:,:2]+boxes[:,2:])*.5
        wh=boxes[:,2:]-boxes[:,:2]
        target=np.column_stack([center,wh])/np.array([256,192,256,192],np.float32)
        return tuple(torch.from_numpy(u) for u in (x,ids,target,y[ids]))


def collate(items):
    images,classes,boxes,masks=zip(*items)
    return dict(img=torch.stack(images).permute(0,3,1,2).contiguous(),cls=torch.cat(classes).float(),
                bboxes=torch.cat(boxes),masks=torch.cat(masks),
                batch_idx=torch.cat([torch.full((len(v),),i,dtype=torch.long) for i,v in enumerate(classes)]))


def data(expected):
    root,rows=read_index(expected)
    with ThreadPoolExecutor(4) as pool:
        samples=list(pool.map(lambda r:sample(root,r),rows))
    return [[s for s,r in zip(samples,rows) if r["split"]==split] for split in ("train","validation")]


def forward(module,batch):
    # Upsample 2x to expose small cubes to the stride-8 head. No new detail is created.
    x=F.interpolate(batch["img"].float()/255,size=(384,512),mode="bilinear",align_corners=False)
    batch["img"]=x
    pred=module(x)
    raw=getattr(module,"module",module)
    # The wheel's loss returns a per-component vector multiplied by local batch size.
    with torch.autocast(device_type=x.device.type,enabled=False):
        def full(v):
            if isinstance(v,(tuple,list)):
                return type(v)(full(z) for z in v)
            return v.float()
        loss,parts=raw.loss(batch,full(pred))
    return loss.sum()/len(x),parts,pred


def score(batch,pred,names=NAMES):
    """One Boolean mask per visible instance. Match in score order within each image and class."""
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    z,(_,_,protos)=pred
    detections=non_max_suppression(z.float().clone(),.01,.7,nc=len(names),max_det=50,max_time_img=3.)
    rows=[]
    for i,det in enumerate(detections):
        take=batch["batch_idx"]==i
        cls=batch["cls"][take].long().tolist()
        gt=batch["masks"][take]
        guess=[]
        if len(det):
            masks=process_mask(protos[i].float(),det[:,6:],det[:,:4],(384,512),upsample=True)
            masks=F.interpolate(masks[:,None].float(),size=gt.shape[-2:],mode="nearest")[:,0].bool()
            for j,(c,p) in enumerate(zip(det[:,5].long().tolist(),det[:,4].tolist())):
                if c in cls:
                    truth=gt[cls.index(c)]
                    overlap=float((truth&masks[j]).sum()/(truth|masks[j]).sum().clamp_min(1))
                else:
                    overlap=0.
                guess.append((c,p,overlap))
        rows.append((cls,guess))
    return rows


def report(rows,names=NAMES):
    # These scene families have at most one labelled instance of each class.
    result={}
    for k,name in enumerate(names):
        n=sum(k in cls for cls,_ in rows)
        if n==0:
            continue
        items=sorted(((p,i,io) for i,(_,g) in enumerate(rows) for c,p,io in g if c==k),reverse=True)
        aps=[]
        for z in range(10):
            threshold=.5+z*.05
            hit=set()
            tp=[]
            for p,i,io in items:
                valid=io>=threshold and i not in hit
                if valid:
                    hit.add(i)
                tp.append(int(valid))
            acc=np.cumsum(tp)
            precision=acc/np.arange(1,len(items)+1)
            recall=acc/n
            aps.append(np.mean([precision[recall>=r].max(initial=0.) for r in np.linspace(0,1,101)]))
            if z==0:
                count=sum(p>=.25 for p,_,_ in items)
                ok=sum(tp[:count])
        result[name]=dict(instances=n,precision=ok/max(count,1),recall=ok/n,f1=2*ok/(count+n),
                          mask_ap50=float(aps[0]),mask_ap=float(np.mean(aps)))
    return result
