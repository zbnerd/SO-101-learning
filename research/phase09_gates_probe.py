"""Kaggle only. HOME input capture and offline, non-actuating gate attribution."""
import csv
import inspect
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

from phase09_pair_roll import h, parallel, rig, old, fingerprint
from phase09_active import hide_robot
from phase09_fsm_task import bins, cam, Integrated
from phase09_reobserve import policy, detect
import phase09_watch as watch


def fixtures():
    with open("seeds.csv") as f:
        return list(csv.DictReader(f))


def layout(row):
    group,s=row["group"],int(row["seed"])
    with patch.dict(old.START,{group:s}):
        scene=old.layout(group,s)
    assert fingerprint(scene)==row["scene"]
    return scene


def ortho(t,r):
    r.enable_segmentation_rendering()
    try:
        r.update_scene(t.d,camera="top",scene_option=t.opts)
        a=r.render()
        return np.where(a[...,1]==t.mj.mjtObj.mjOBJ_GEOM,a[...,0],-1)
    finally:
        r.disable_segmentation_rendering()


def frame_truth(t,r,scene):
    actual=ortho(t,r)
    with hide_robot(t):
        clear=ortho(t,r)
    out={}
    for name in ("block",scene.shape):
        unseen=np.isin(clear,t.geoms[name])
        mask=np.isin(actual,t.geoms[name])
        out[name]=(mask,unseen,float((unseen & ~mask).sum()/max(1,unseen.sum())))
    return actual,out


def bin_metrics(packet):
    """Instrument the unmodified comparator without inferring the floor from min confidence."""
    src=inspect.getsource(bins.destination)
    src=src.replace("        candidates.append(Bin(", """        diag.update(rim=coverage,floor_frac=fraction,floor_area=seen,raised=int(raised.sum()),
                    occluder=int(occluder),radius_ok=int(inner.min()/2>=radius))
        candidates.append(Bin(""")
    ns=dict(vars(bins),diag={})
    exec(src,ns)
    b,status=ns["destination"](packet)
    return b,status,ns["diag"]


def unknown(data,refs,items):
    mask=refs["top"]-data["top"][0]>.002
    for a in items:
        mask &= ~a.mask
    return mask


def gates(items,orphan,b):
    failures=[]
    if orphan:
        failures.append("orphan")
    if len(items)!=2:
        failures.append("count")
    if b is None or not any(o.class_name==b.name for o in items):
        failures.append("destination")
    for x in items:
        if x.status!="visible":
            failures.append(x.status)
    blocks=[x for x in items if x.class_name=="block"]
    if len(blocks)!=1:
        failures.append("identity")
    for x in blocks:
        if x.streak<3:
            failures.append("track")
        if not x.confirmed:
            failures.append("front")
    return sorted(set(failures))


def record(t,r,scene,s,view,sequence,model,b,tables):
    frames,objects,pixels,missing=tables
    ids,truth=frame_truth(t,r,scene)
    store={"ids":ids}
    for k in ("top","front"):
        r.update_scene(t.d,camera=k,scene_option=t.opts)
        store["rgb_"+k]=r.render().copy()
    for k,(mask,full,occ) in truth.items():
        store[k]=mask
        store[k+"_clear"]=full
    for i,(items,n,data,refs,ms) in enumerate(sequence):
        key=dict(seed=s,view=view,frame=i)
        depth,camera=data["top"]
        for k,(z,c) in data.items():
            store[k+str(i)]=z
            store[k+"_reference"]=refs[k]
            store[k+"_camera"]=np.r_[c.origin,c.rotation.ravel(),c.fovy]
        unk=unknown(data,refs,items)
        assert n==unk.sum()
        store["unmatched"+str(i)]=unk
        nc,labels,stats,_=cv2.connectedComponentsWithStats(unk.astype(np.uint8),8)
        for y,x in zip(*np.nonzero(unk)):
            g=int(ids[y,x])
            idx=labels[y,x]
            body=t.m.body(int(t.m.geom_bodyid[g])).name if g>=0 else "background"
            pixels.append(dict(**key,x=x,y=y,component=idx,area=stats[idx,4],
                               delta_mm=1000*(refs["top"][y,x]-depth[y,x]),geom=g,body=body))
        for name,(mask,_,occ) in truth.items():
            missing.append(dict(**key,name=name,present=1,pixels=mask.sum(),arm_occlusion=occ,
                           recognized=int(any(o.class_name==name and np.any(o.mask&mask) for o in items))))
        for j,x in enumerate(items):
            store[f"mask{i}_{j}"]=x.mask
            overlap={k:int((x.mask&v[0]).sum()) for k,v in truth.items()}
            name=max(overlap,key=overlap.get)
            gt=np.r_[scene.cube[:2],t.d.body("block").xpos[2]] if name=="block" else np.r_[scene.dest[:2],.024]
            delta=x.position-gt
            objects.append(dict(**key,item=j,name=x.class_name,p=x.confidence,status=x.status,streak=x.streak,
                    track=x.object_id,front=int(x.confirmed),sigma=x.uncertainty_mm,pixels=int(x.mask.sum()),
                    x=x.position[0],y=x.position[1],z=x.position[2],height=x.top[2],box="|".join(map(str,x.bbox)),
                    truth=name if overlap[name] else "other",overlap=overlap[name],
                    error_mm=np.linalg.norm(delta)*1000 if overlap[name] else "",dx_mm=delta[0]*1000,dy_mm=delta[1]*1000,dz_mm=delta[2]*1000))
        goal,status,diag=bin_metrics((data,refs))
        fails=gates(items,n,b)
        frames.append(dict(**key,orphan=n,components=nc-1,reject="|".join(fails),
                    bin=status,objects=len(items),cutoff=model[-1],latency_ms=ms,
                    without_orphan=int(set(fails)<= {"orphan"}),**diag))
    np.savez_compressed(h.OUT/"sensors"/f"{s}_{view}.npz",**store)


def run(t,r,model,row,tables):
    scene=layout(row)
    s=int(row["seed"])
    t.configure(s,False)
    t.place(scene.props(cam.scene.prop))
    _,(b,status)=bins.observe(t,r,s,0)
    first=status
    if status!="clear":
        _,(b,status)=bins.observe(t,r,s,1)
    views=[]
    orig=watch.sample
    def trace(t,r,model,seed,frame):
        if not frame:
            views.append((t.m.cam_pos[t.top].copy(),[]))
        out=orig(t,r,model,seed,frame)
        views[-1][1].append(([a.item for a in out[0]],*out[1:]))
        return out
    with patch.object(watch,"sample",trace):
        obs,items,why=cam.servo.initial(t,r,model,s,"block")
        reason=why
        ok=bool(obs is not None and len(items)==2 and b is not None and any(x.class_name==b.name for x in items))
        remedied=False
        if status=="clear" and why=="scene":
            obs,items,why=Integrated().review(t,r,model,s,b,items)
            remedied=obs is not None
            ok=remedied
    # Only after all decisions. No policy receives a reference mask or scene label.
    before=t.m.cam_pos[t.top].copy()
    for j,(pos,seq) in enumerate(views):
        t.m.cam_pos[t.top]=pos
        t.mj.mj_forward(t.m,t.d)
        record(t,r,scene,s,j,seq,model,b,tables)
    t.m.cam_pos[t.top]=before
    t.mj.mj_forward(t.m,t.d)
    assert t.d.time==0
    items,n=views[0][1][-1][:2]
    failures=gates(items,n,b)
    allow=status=="clear" and ok
    observed="" if allow else "bin_"+status if status!="clear" else "target_"+why
    expected=row["reason"] if int(row["common"]) else ""
    return dict(seed=s,group=row["group"],shape=row["shape"],first_bin=first,bin=status,
                initial=reason if status=="clear" else "diagnostic_only",recheck=int(remedied),
                views=len(views),original=expected,replayed=observed,match=int(expected==observed),
                allow=int(allow),reject="|".join(failures),orphan=n,
                orphan_only=int(status=="clear" and not allow and failures==["orphan"]))


def worker(index):
    torch.set_num_threads(1)
    (h.OUT/"sensors").mkdir(exist_ok=True)
    rows=[]
    tables=([],[],[],[])
    with rig() as (t,r,p,model):
        if index==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,numpy=np.__version__,
                                      depth=policy.DEPTH_SHA,torch=torch.__version__,dispatch=False)))
        for row in fixtures()[index::3]:
            rows.append(run(t,r,model,row,tables))
            print("DONE",row["seed"],rows[-1]["match"],flush=True)
    return rows,*tables


if __name__=="__main__":
    parallel(worker,("audit","frames","objects","orphans","visibility"))
