"""Post-hoc CPU localization diagnostic on simulated validation twins only."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from phase10_rpl_field import ROOT,OUT,real
from phase10_full_shift import cases


def iou(a,b):
    return float((a & b).sum()/(a | b).sum().clamp_min(1))


@torch.no_grad()
def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    scene=[r for r in cases(cfg) if r[1]!="real"]
    file,=ROOT.rglob("rpl_full_real/final.pt")
    assert real.hashfile(file)==cfg["sha256"]["Full"]
    net=real.model().eval()
    net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["net"],strict=True)
    # load_model adds the pinned private wheel to this process.
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    seen={}
    for j in range(0,len(scene),8):
        group=scene[j:j+8]
        x=torch.from_numpy(np.stack([r[-2] for r in group])).permute(0,3,1,2)
        z,(_,_,protos)=net(F.interpolate(x.float()/255,(384,512),mode="bilinear",align_corners=False))
        output=non_max_suppression(z.float().clone(),.01,.7,nc=1,max_det=50,max_time_img=3.)
        for i,(item,det) in enumerate(zip(group,output,strict=True)):
            uid,domain,_,_,present,_,mask=item
            gt=torch.from_numpy(mask)
            top=torch.zeros_like(gt)
            best=low=0.
            if len(det):
                masks=process_mask(protos[i].float(),det[:,6:],det[:,:4],(384,512),upsample=True)
                masks=F.interpolate(masks[:,None].float(),(96,128),mode="nearest")[:,0].bool()
                if det[0,4]>=.25:
                    top=masks[0]
                if present:
                    low=max(iou(m,gt) for m in masks)
                    best=max((iou(m,gt) for m in masks[det[:,4]>=.25]),default=0.)
            seen[uid]=(domain,gt,top,best,low)
    rows=[]
    for uid,(domain,gt,top,best,low) in seen.items():
        if not uid.endswith("-1"):
            continue
        _,empty,other,_,_=seen[uid[:-1]+"0"]
        assert gt.any() and not empty.any()
        both=bool(top.any() and other.any())
        distance=None
        if both:
            distance=float(torch.linalg.norm(top.nonzero().float().mean(0)-other.nonzero().float().mean(0)))
        rows.append(dict(uid=uid,domain=domain,mask_px=int(gt.sum()),pred_px=int(top.sum()),
                         absent_px=int(other.sum()),iou=iou(top,gt),max_iou=best,max_iou_001=low,
                         both=int(both),twin_iou=iou(top,other) if both else None,center_px=distance))
    assert len(rows)==480
    with (OUT/"twins.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
