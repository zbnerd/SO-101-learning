"""Private Kaggle CPU verification of Whole Resume v2, followed by frozen RGB validation."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
import phase10_full_shift as shift
from phase10_rpl_receipt import digest,snapshot


def verify(folder,cfg):
    for name,h in cfg["metrics"].items():
        if digest(folder/name)!=h:
            raise ValueError("Different saved run: "+name)
    p=json.loads((folder/"progress.json").read_text())
    assert p["completed"] and p["signature"]==cfg["signature"]
    assert p["saved"]==p["step"]==p["steps"]==74160 and p["val_step"]==p["val_steps"]==3923
    assert p["images"]==4746180 and p["validation"]["images"]==125507
    exports=[snapshot(folder/name) for name in ("final.pt","best.pt")]
    slots=[]
    for name in ("resume-0.pt","resume-1.pt"):
        ck=snapshot(folder/name)
        signature=sha256(json.dumps(ck["config"],sort_keys=True).encode()).hexdigest()
        assert signature==ck["signature"]==cfg["signature"]
        assert ck["step"]==ck["cursor"]==ck["sched"]["last_epoch"]==74160
        assert ck["schedule"]==[74160,3923] and ck["rank_samples"]==p["rank_samples"]
        assert ck["world_size"]==len(ck["rng"])==2 and ck["opt"]["state"]
        assert all(len(v)==4 and v[0].numel() and v[1].numel() for v in ck["rng"])
        assert all(torch.isfinite(t).all() for t in ck["net"].values())
        assert all(torch.isfinite(t).all() for s in ck["opt"]["state"].values() for t in s.values() if torch.is_tensor(t))
        assert ck["totals"][0]/p["images"]==p["mean"] and ck["scaler"]["scale"]==p["scale"]>0
        assert ck["opt"]["param_groups"][0]["lr"]==p["lr"] and ck["fp32_retries"]==p["fp32_retries"]
        assert ck["complete"]==(name==p["path"]) and ck["validation_step"]==(3923 if ck["complete"] else 3800)
        # No weight updates between the last two validation saves.
        for x in exports:
            assert x["step"]==74160 and x["epoch"]==1 and x["config"]==ck["config"]
            assert x["net"].keys()==ck["net"].keys() and all(torch.equal(t,x["net"][k]) for k,t in ck["net"].items())
            if ck["complete"]:
                assert x["validation"]==ck["validation"]
        if ck["complete"]:
            n,loss,hits,overlap=ck["validation"]
            assert dict(images=n,loss=loss/n,hit50=hits/n,mean_iou=overlap/n)==p["validation"]
        slots.append(dict(name=name,step=ck["step"],validation_step=ck["validation_step"],
                          optimizer_states=len(ck["opt"]["state"]),ranks=len(ck["rng"]),complete=ck["complete"]))
    names=("best.pt","final.pt","resume-0.pt","resume-1.pt")
    return dict(verified=True,slots=slots,sha256={k:digest(folder/k) for k in names},
                sizes={k:(folder/k).stat().st_size for k in names},commands=0,optimizer_steps=0,
                torch=str(torch.__version__),config=cfg)


@torch.no_grad()
def evaluate(net,items):
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    rows=[]
    for j in range(0,len(items),8):
        group=items[j:j+8]
        x=torch.from_numpy(np.stack([r[-2] for r in group])).permute(0,3,1,2)
        z,(_,_,protos)=net(F.interpolate(x.float()/255,(384,512),mode="bilinear",align_corners=False))
        dets=non_max_suppression(z.float().clone(),.01,.7,nc=1,max_det=50,max_time_img=3.)
        for i,(item,det) in enumerate(zip(group,dets,strict=True)):
            uid,domain,group_name,shape,present,_,mask=item
            gt=torch.from_numpy(mask)
            n=int((det[:,4]>=.25).sum())
            top=torch.zeros_like(gt)
            if n:
                masks=process_mask(protos[i].float(),det[:,6:],det[:,:4],(384,512),upsample=True)
                top=F.interpolate(masks[:,None].float(),(96,128),mode="nearest")[0,0].bool()
            iou=float((gt&top).sum()/(gt|top).sum().clamp_min(1))
            rows.append(dict(stage="Whole",domain=domain,group=group_name,shape=shape,uid=uid,
                             present=int(present),mask_px=int(gt.sum()),pred_px=int(top.sum()),
                             confidence=float(det[0,4]) if n else 0.,detections=n,top_iou=iou,
                             hit=int(present and iou>=.5),false_alarm=int(not present and n>0)))
    return rows


if __name__=="__main__":
    torch.set_num_threads(2)
    cfg=json.loads(Path("rpl.json").read_text())
    root,=shift.field.ROOT.rglob("rpl_whole_mix/progress.json")
    output=shift.field.OUT
    info=verify(root.parent,cfg)
    net=shift.model().eval()
    net.load_state_dict(snapshot(root.parent/"final.pt")["net"],strict=True)
    (output/"whole_receipt.json").write_text(json.dumps(info,indent=2))
    cases=shift.cases(cfg)
    assert len(cases)==1024
    start=perf_counter()
    rows=evaluate(net,cases)
    elapsed=perf_counter()-start
    totals={d:shift.field.summarize([r for r in rows if r["domain"]==d]) for d in ("real","stock","randomized")}
    with (output/"whole.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (output/"whole.json").write_text(json.dumps(dict(seconds=elapsed,domains=totals),indent=2,allow_nan=False))
    print(totals,flush=True)
