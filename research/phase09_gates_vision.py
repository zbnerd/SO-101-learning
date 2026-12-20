"""Compare frozen detectors without sending any of their predictions to a controller."""
from collections import defaultdict
from time import perf_counter
import json
import numpy as np
import torch

from phase09_gates_probe import h, fixtures, policy, layout, rig, cam
from phase09_multiyolo import MultiGrid, backbone, decode, ins, cat, metrics, pinned

SHA={"grid":"8c2648071be4f4e9648171dd970374ecf862826536fc64faa45614baf5f21b0c",
     "transfer":"a09a2ce5a81b38827c46ef49015e0ae1803e26eb39c583a3a2fc1fb26ea5d762"}


def init():
    nets={}
    layers=backbone()
    for k in SHA:
        pt,=[f for f in h.INPUT.rglob(k+".pt") if h.digest(f)==SHA[k]]
        info=torch.load(pt,map_location="cpu",weights_only=True)
        assert list(info["classes"])==list(cat.NAMES) and info["threshold"]==.2
        net=MultiGrid(len(cat.NAMES),layers if k=="transfer" else None)
        net.load_state_dict(info["weights"])
        nets[k]=net.eval()
    pt,=h.INPUT.rglob("yolo11n-seg.pt")
    return nets,pinned.load_model(pt,"cpu")


def point(mask,z,camera):
    if mask.sum()<5:
        return np.full(3,np.nan)
    f=ins.describe(mask,None,z,camera,"depth")
    return np.r_[f["xy"],f["z"]/2]


def candidates(rgb,z,c,ref,model,nets,seg):
    tic=perf_counter()
    obs=policy.observe((None,z,None,ref,c),model)
    a=[(np.r_[x.bbox,x.confidence,x.class_id],x.mask,x.position) for x in obs if x.class_id>=0]
    elapsed={"A":1000*(perf_counter()-tic)}
    out={"A":a}
    fg=ref-z>.002
    for label,key in (("B","grid"),("Bt","transfer")):
        tic=perf_counter()
        boxes=decode(nets[key](torch.from_numpy(rgb.copy())[None]))[0]
        group=[]
        for box in boxes:
            left,top,right,bottom=np.maximum(0,np.rint(box[:4])).astype(int)
            mask=np.zeros_like(fg)
            mask[top:bottom,left:right]=fg[top:bottom,left:right]
            group.append((box,mask,point(mask,z,c)))
        elapsed[label]=1000*(perf_counter()-tic)
        out[label]=group
    tic=perf_counter()
    result,=seg.predict(np.ascontiguousarray(rgb[...,::-1]),device="cpu",imgsz=640,conf=.10,iou=.70,
                        retina_masks=True,verbose=False,save=False,augment=False,max_det=100)
    # COCO is class-agnostic here. Only the depth classifier supplies registered IDs.
    out["C"]=[]
    if result.masks is not None:
        for mask,box in zip(result.masks.data.cpu().numpy(),result.boxes.data.cpu().numpy()):
            area=(mask>.5)&fg
            if area.sum()<5:
                continue
            f=ins.describe(area,None,z,c,"depth")
            d,=ins.classify(model[0],[f])
            if d[4]>=model[2]:
                out["C"].append((np.r_[box[:4],box[4],d[5]],area,point(area,z,c)))
    elapsed["C"]=1000*(perf_counter()-tic)
    tic=perf_counter()
    out["D"]=[x for x in a if any(b[5]==x[0][5] and b[4]>=.2 and metrics.iou(b[:4],x[0][None,:4])[0]>=.5
                                  for b,_,_ in out["B"])]
    elapsed["D"]=elapsed["A"]+elapsed["B"]+1000*(perf_counter()-tic)
    return out,elapsed


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    nets,seg=init()
    rows,boxes,marks=[],[],[]
    preds=defaultdict(list)
    paths={p.name:p for p in h.INPUT.rglob("*_0.npz") if p.parent.name=="sensors"}
    (h.OUT/"overlays").mkdir(exist_ok=True)
    with rig() as (t,r,p,model):
        thresholds={"A":model[-1],"B":.2,"Bt":.2,"C":.1,"D":model[-1]}
        for ex in fixtures()+[dict(seed=str(3912000+j),other=name) for j,name in enumerate(["puck","cross"]*5)]:
            s=int(ex["seed"])
            if ex.get("other"):
                name=ex["other"]
                t.configure(s,False)
                t.place([cam.scene.prop(name,[.19,.14+.002*(s%5)],s%5)])
                data,refs=t.snapshot(r,s,2)
                z,c=data["top"]
                ref=refs["top"]
                r.update_scene(t.d,camera="top",scene_option=t.opts)
                rgb=r.render().copy()
                gt=[]
            else:
                scene=layout(ex)
                with np.load(paths[f"{s}_0.npz"]) as d:
                    rgb,z,ref,cal=d["rgb_top"],d["top2"],d["top_reference"],d["top_camera"]
                    c=ins.Camera(cal[:3],cal[3:12].reshape(3,3),cal[-1],z.shape)
                    gt=[]
                    for k,xy,high in (("block",scene.cube,.0145),(scene.shape,scene.dest,.024)):
                        mask=d[k]
                        gt.append(dict(cls=cat.NAMES.index(k),box=ins.bbox(mask) if mask.any() else [0]*4,
                                    mask=mask,xyz=np.r_[xy[:2],high],occlusion=1-mask.sum()/max(1,d[k+"_clear"].sum())))
            out,times=candidates(rgb,z,c,ref,model,nets,seg)
            rows.append(dict(gt=gt))
            display={}
            for name,detections in out.items():
                det=np.asarray([a for a,_,_ in detections]).reshape(-1,6)
                preds[name].append(det)
                filtered=[x for x in detections if x[0][4]>=thresholds[name]]
                display[name]=np.array([x[1] for x in filtered],bool).reshape(-1,*z.shape)
                marks.append(dict(seed=s,method=name,ms=times[name],count=len(filtered),unknown=ex.get("other",""),
                                  false_object=int(bool(filtered) and not gt)))
                for j,(b,mask,xyz) in enumerate(filtered):
                    boxes.append(dict(seed=s,method=name,idx=j,name=cat.NAMES[int(b[5])],p=b[4],
                                 left=b[0],top=b[1],right=b[2],bottom=b[3],x=xyz[0],y=xyz[1],z=xyz[2]))
                for g in gt:
                    matches=[(metrics.iou(b[:4],np.array([g["box"]]))[0],mask,xyz)
                             for b,mask,xyz in filtered if b[5]==g["cls"]]
                    iou,mask,xyz=max(matches,key=lambda m:m[0],default=(0,None,None))
                    hit=iou>=.5
                    marks.append(dict(seed=s,method=name,truth=cat.NAMES[g["cls"]],occ=g["occlusion"],hit=int(hit),
                                 iou=iou,mask_iou=(mask&g["mask"]).sum()/max(1,(mask|g["mask"]).sum()) if hit else 0,
                                 error_mm=1000*np.linalg.norm(xyz-g["xyz"]) if hit and np.isfinite(xyz).all() else ""))
            np.savez_compressed(h.OUT/"overlays"/f"{s}.npz",**display)
            print("DONE",s,flush=True)
    summary=[]
    for name,all_pred in preds.items():
        for label in ("block","round_bin","square_bin"):
            score=metrics.scores(metrics.matches(rows[:120],all_pred[:120],cat.NAMES.index(label)),thresholds[name])
            summary.append(dict(method=name,label=label,**score))
    for name,table in (("scores",summary),("boxes",boxes),("matches",marks)):
        h.write(name+".csv",table)
    (h.OUT/"runtime.json").write_text(json.dumps(dict(torch=torch.__version__,sha=SHA,ultralytics=pinned.VERSION,
                    thresholds=thresholds,segmentation="COCO mask + frozen depth classifier")))


if __name__=="__main__":
    main()
