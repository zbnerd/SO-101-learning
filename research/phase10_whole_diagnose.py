"""Post-hoc mask inspection for failed validation scenes. No tuning or execution."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import phase10_full_shift as shift
from phase10_rpl_receipt import digest,snapshot


def iou(a,b):
    return float((a&b).sum()/(a|b).sum().clamp_min(1))


@torch.no_grad()
def inspect(cfg):
    f,=shift.field.ROOT.rglob("rpl_whole_mix/final.pt")
    assert digest(f)==cfg["weights"]
    net=shift.model().eval()
    net.load_state_dict(snapshot(f)["net"],strict=True)
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    items=shift.cases(cfg)
    expected=set(cfg["uids"])
    ref={item[0]:torch.from_numpy(item[-1]) for item in items if item[0] in expected}
    assert ref.keys()==expected
    results=[]
    for j in range(0,len(items),8):
        group=items[j:j+8]
        if not any(r[0] in expected for r in group):
            continue
        x=torch.from_numpy(np.stack([r[-2] for r in group])).permute(0,3,1,2)
        z,(_,_,protos)=net(F.interpolate(x.float()/255,(384,512),mode="bilinear",align_corners=False))
        dets=non_max_suppression(z.float().clone(),.01,.7,nc=1,max_det=50,max_time_img=3.)
        for i,(item,det) in enumerate(zip(group,dets,strict=True)):
            uid=item[0]
            if uid not in expected:
                continue
            target=ref[uid[:-1]+"1"]
            top=torch.zeros_like(target)
            values=[]
            if len(det):
                masks=process_mask(protos[i].float(),det[:,6:],det[:,:4],(384,512),upsample=True)
                masks=F.interpolate(masks[:,None].float(),(96,128),mode="nearest")[:,0].bool()
                top=masks[0]
                values=[iou(mask,target) for mask in masks]
            results.append(dict(uid=uid,domain=item[1],group=item[2],present=int(item[4]),
                          candidates_001=len(det),top_score=float(det[0,4]) if len(det) else 0.,
                          top_px=int(top.sum()),reference_px=int(target.sum()),
                          top_vs_present_iou=iou(top,target),best_vs_present_iou=max(values,default=0.),
                          max_matching_score=max((float(det[k,4]) for k,v in enumerate(values) if v>=.5),default=0.)))
    assert len(results)==len(expected)
    return results


if __name__=="__main__":
    torch.set_num_threads(2)
    cfg=json.loads(Path("rpl.json").read_text())
    rows=inspect(cfg)
    with (shift.field.OUT/"diagnostic.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (shift.field.OUT/"diagnostic.json").write_text(json.dumps(dict(config=cfg,rows=len(rows),commands=0,optimizer_steps=0),indent=2))
