"""Disjoint diagnostic notebook. There is no motion dispatcher or policy hook here."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from functools import lru_cache
import json
import resource
import numpy as np
import cv2
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from phase09_gates_probe import bins,h,fixtures,policy,rig,parallel,detect
from phase09_gates_graph import fixture, Body,Scene,search,SUPPORTED
from phase09_gates_axes import fit,passes
from phase09_expert import wire,verify,filehash
from phase09_feedback import scenes,h as ref
from phase09_gates_ledger import episode
from phase09_pitch_space import envelopes


def packet(data,index=None):
    images,empty={},{}
    for name in ["top","front"]:
        cal=data[name+("_cal" if index is None else "_camera")]
        z=data[name+("" if index is None else str(index))]
        images[name]=z,policy.ins.Camera(cal[:3],cal[3:12].reshape(3,3),cal[-1],z.shape)
        empty[name]=data[name+("_ref" if index is None else "_reference")]
    return images,empty


def smooth(values):
    if not len(values):
        return {}
    ema=kf=values[0]
    variance=4.
    for point in values[1:]:
        ema=.5*point+.5*ema
        variance+=.25
        k=variance/(variance+4.)
        kf=kf+k*(point-kf)
        variance*=1-k
    return dict(last=values[-1],ema=ema,kalman=kf,mean=np.mean(values,axis=0))


def variants(data,model,row):
    seed=int(row["seed"])
    frames=[packet(data,i) for i in range(3)]
    stack=np.stack([f[0]["top"][0] for f in frames])
    z,c=frames[-1][0]["top"]
    rgb=data["rgb_top"].astype(float)
    target=np.array([float(row[k]) for k in ("cube_x","cube_y")])
    dest=np.array([float(row[k]) for k in ("dest_x","dest_y")])
    raw=(frames[-1][1]["top"]-z)>.002
    track=policy.Tracker()
    seen=[]
    for images,empty in frames:
        obs,orphan=detect(images,empty,model)
        seen.append(track.update(obs))
    matches=[[a for a in items if a.class_name=="block"] for items in seen]
    pts=[o[0].position[:2] for o in matches if len(o)==1]
    history=smooth(pts)
    ids=[o[0].object_id for o in matches if len(o)==1]
    trackdata=dict(seed=seed,hits=len(pts),changes=sum(i!=j for i,j in zip(ids,ids[1:])),
        **{k:1000*np.linalg.norm(x-target) for k,x in history.items()})
    rows=[]
    points,blank,mask=bins.cloud(frames[-1])
    table=points[~mask & (np.abs(blank[:,:,2])<.003) & np.isfinite(z)][::17]
    if len(table)>=3:
        # RANSAC fit on visible background points. Never clear unknown cells.
        rng=np.random.default_rng(803)
        best=-1
        for _ in range(24):
            a,b,c0=table[rng.choice(len(table),3,replace=False)]
            normal=np.cross(b-a,c0-a)
            if np.linalg.norm(normal)<1.e-8:
                continue
            normal/=np.linalg.norm(normal)
            hit=abs((table-a)@normal)<.001
            if hit.sum()>best:
                best=int(hit.sum())
                trackdata.update(plane_fraction=hit.mean(),plane_mm=1000*abs(a@normal),
                                 tilt=np.degrees(np.arccos(np.clip(abs(normal[2]),0.,1.))))
    for key in ("original","median","bilateral","temporal","rgb_depth","box","consensus"):
        tic=perf_counter()
        if key=="median":
            img=cv2.medianBlur(z.astype("f"),3)
        elif key=="bilateral":
            img=cv2.bilateralFilter(z.astype("f"),5,.002,2.)
        elif key in ("temporal","consensus"):
            img=np.median(stack,axis=0)
        else:
            img=z
        images=frames[-1][0]|{"top":(img,c)}
        refs=frames[-1][1]
        obs,n=detect(images,refs,model)
        b,status=bins.destination((images,refs))
        xyz,_,fg=bins.cloud((images,refs))
        filtered=int((raw&~fg).sum())
        unknown=raw.copy()
        cubes=[]
        for o in obs:
            unknown&=~o.mask
            if o.class_name!="block":
                continue
            point=o.position[:2]
            if key in ("rgb_depth","consensus"):
                colors=rgb[o.mask]
                # Reject outlying colors within the depth proposal, no change to occupancy.
                colors=colors/np.maximum(1.,colors.sum(1,keepdims=True))
                near=np.linalg.norm(colors-np.median(colors,axis=0),axis=1)
                xyzs=xyz[o.mask][near<=np.percentile(near,80)]
                if len(xyzs)<5:
                    continue
                point=.5*(point+np.median(xyzs[:,:2],axis=0))
            if key in ("box","consensus"):
                box=cv2.minAreaRect(xyz[o.mask,:2].astype("f"))
                point=np.asarray(box[0]) if key=="box" else .5*(point+box[0])
            cubes.append((point,o))
        dt=(perf_counter()-tic)*1000
        truth=data["block"]
        tp=[(p,o) for p,o in cubes if (truth&o.mask).sum()>=.5*(truth|o.mask).sum()]
        valid=len(tp)==1
        a=tp[0][1] if valid else None
        rows.append(dict(seed=seed,method=key,detected=len(cubes),tp=int(valid),fp=len(cubes)-int(valid),
                   fn=int(not valid),xy_mm=1000*np.linalg.norm(tp[0][0]-target) if valid else None,
                   depth_valid=np.isfinite(img).mean(),unassigned=n,unknown=int(unknown.sum()),
                   removed=filtered,bin=status,bin_mm=1000*np.linalg.norm(b.center-dest) if b else None,
                   rim=b.coverage if b else None,confidence=a.confidence if valid else None,
                   width_error_mm=1000*(np.mean(a.dimensions[:2])-.028) if valid else None,
                   arm_occlusion=1-truth.sum()/max(1,data["block_clear"].sum()),latency_ms=dt,
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,executed=0))
    return rows,trackdata


def scene_from(obj,xy,valid):
    bodies=tuple(Body(**(x|dict(position=tuple(x["position"]),history=tuple(map(tuple,x["history"])))))
                 for x in obj["objects"])
    return Scene(bodies,tuple(xy),tuple(map(tuple,obj["FreeRegion"])),bool(valid))


def ik(p,db):
    @lru_cache(None)
    def probe(xy,z,yaw):
        az=np.arctan2(xy[1],xy[0])
        for tilt in ([.16,.24,.32] if z>.05 else [0.,.08]):
            for w in (0.,1.55,-1.55):
                start=np.r_[-az,-.35,.35,1.25,w,.4]
                q,info=fit(p,start,np.r_[xy,z],yaw,.4,tilt,reverse=True)
                db.event("ik",channel="truth",start=start,xy=xy,z=z,yaw=yaw,tilt=tilt,**info)
                if passes(info) and info["contact_free"]:
                    return True
        return False
    def check(x,end,yaw,via):
        pts=[("pre",x.position,x.height+.05),("pinch",x.position,x.height*.5+.004)]
        if via:
            pts.append(("via",via,.115))
        for k,pos,z in [*pts,("above",end,.105),("place",end,x.height*.5+.009)]:
            if not probe(pos,z,yaw):
                return k
        return ""
    return check


def isolate(root,p):
    meta=verify(root)
    seed=int(meta["seed"])
    level=(seed-3970000)//100
    props=fixture(seed,level)
    assert sha256(wire(props)).hexdigest()==meta["scene"]
    def one(name,kind):
        rows=(json.loads(line) for line in (root/(name+".jsonl")).read_text().splitlines())
        return [r["data"] for r in rows if r["kind"]==kind][-1]
    pred=one("plans","graph")
    with np.load(root/"sensor/depth2.npz") as data:
        frame=packet(data)
        b,status=bins.destination(frame)
        det=one("sensor","observation")
        valid=(status=="clear" and not det["orphan"] and
               len(pred["scene"]["objects"])==len(det["objects"])-1)
        s=scene_from(pred["scene"],b.center if b else (),valid)
        def required(x):
            return all(sum(o.kind==k for o in x.objects)==pred["request"].count(k) for k in set(pred["request"]))
        s=replace(s,verified=valid and required(s))
        xyz=bins.cloud(frame)[0]
        clouds={o.key:xyz[data["mask"+o.key]] for o in s.objects}
        def refined(x):
            mask=data["mask"+x.key]
            pts=xyz[mask,:2]
            if len(pts)<5:
                return x
            c,r=cv2.minEnclosingCircle(pts.astype("f"))
            return replace(x,radius=float(r+np.linalg.norm(x.position-np.asarray(c))))
        improved=replace(s,objects=tuple(refined(o) for o in s.objects))
    truth=scene_from(one("truth","graph")["scene"],props[1]["xy"],True)
    pairs={}
    details=[]
    if s.objects:
        distances=cdist([o.position for o in s.objects],[o.position for o in truth.objects])
        for i,j in zip(*linear_sum_assignment(distances)):
            if distances[i,j]>.04:
                continue
            a,z=s.objects[i],truth.objects[j]
            pairs[a.key]=z
            details.append(dict(seed=seed,level=level,key=a.key,actual=z.kind,predicted=a.kind,
                  xy_mm=distances[i,j]*1000,visible=int(a.visible),nominal_mm=z.radius*1000,
                  observed_mm=a.radius*1000,circle_mm=improved.objects[i].radius*1000,
                  inflation_mm=(a.radius-z.radius)*1000,sigma_mm=a.uncertainty*1000,
                  axis_error_deg=np.degrees(abs((a.yaw-z.yaw+np.pi/4)%(np.pi/2)-np.pi/4)),
                  height_error_mm=1000*(a.height-z.height)))
    def change(a,mode):
        z=pairs.get(a.key)
        if z is None:
            return a
        if a.goal or z.goal:
            if mode==1:
                return replace(a,kind=z.kind,goal=z.goal,graspable=z.graspable,movable=z.movable)
            if mode==2:
                return replace(a,position=z.position)
            if mode==3:
                return replace(a,radius=z.radius,height=z.height,yaw=z.yaw)
        elif mode==5:
            return replace(a,position=z.position,radius=z.radius,height=z.height,yaw=z.yaw)
        return a
    db=episode("sensing",seed,meta["scene"],"diagnostic","query")
    db.meta.update(oracle=True,source_episode=meta["id"])
    check=ik(p,db)
    spatial=[]
    results=[]
    for mode in (0,7,1,2,3,4,5,6):
        x=replace(s,objects=tuple(change(a,mode) for a in s.objects))
        if mode==1:
            x=replace(x,verified=valid and required(x))
        if mode==4:
            x=replace(s,bin_xy=truth.bin_xy,verified=not det["orphan"] and required(s) and
                      len(s.objects)==len(det["objects"])-1)
        if mode in (6,7):
            x=truth if mode==6 else improved
        def log(kind,parent=None,**kw):
            if mode==0 and kind=="candidate" and kw["depth"]==1:
                for gap in envelopes(s,kw["edge"],clouds):
                    spatial.append(dict(seed=seed,level=level,proposal=len(db.records["truth"]),
                        role=kw["edge"]["action"],reason=kw["reason"],
                        entry=int((gap["other"],"entry") in kw["blocking"]),issued=0,**gap))
            return db.event(kind,parent,channel="truth",condition=mode,**kw)
        result=search(x,check,log,"P4","F",16)
        found=bool(result.pop("plan"))
        results.append(dict(seed=seed,level=level,mode=mode,verified=int(x.verified),found=int(found),
            observed=len(s.objects),actual=len(truth.objects),matched=len(pairs),executed=0,**result))
    db.finish(frames=0,physics=0)
    return results,details,spatial


def verify_development():
    import csv
    report=[]
    path,=[p for p in h.INPUT.rglob("receipts.csv") if (p.parent/"blocks").is_dir()]
    with path.open() as stream:
        for r in csv.DictReader(stream):
            folder=path.parent/r["path"]
            assert folder.name.startswith("development-")
            index,payload=folder/"index.json",folder/"payload.zst"
            size=index.stat().st_size+payload.stat().st_size
            assert filehash(index)==r["index"] and filehash(payload)==r["payload"] and size==int(r["size"])
            report.append(dict(track=r["track"],bytes=size,verified=1))
    assert len(report)==98
    h.write("integrity.csv",report)


def worker(i):
    torch.set_num_threads(1)
    roots=sorted(d for d in h.INPUT.rglob("holdout-*-query") if d.is_dir())
    files={p.name:p for p in h.INPUT.rglob("*_0.npz") if p.parent.name=="sensors"}
    assert len(roots)==110 and len(files)>=120
    rows,tracks,plans,errors,gaps=[],[],[],[],[]
    with rig() as (t,r,p,model):
        mj,m,_,_,(qa,ua,*_)=p.empty
        scenes.reset(mj,m,p.d,qa,ua,ref.sample(0,"empty"))
        for item in fixtures()[i::3]:
            with np.load(files[item["seed"]+"_0.npz"]) as d:
                summary,history=variants(dict(d),model,item)
            rows.extend(summary)
            tracks.append(history)
        for root in roots[i::3]:
            q,e,g=isolate(root,p)
            gaps.extend(g)
            plans.extend(q)
            errors.extend(e)
            print("DONE",root.name,flush=True)
        if not i:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=mj.__version__,cpu=True,actuation=False)))
    return rows,tracks,plans,errors,gaps


if __name__=="__main__":
    from phase09_pitch_negative import negative_checks
    h.write("negative.csv",negative_checks())
    verify_development()
    parallel(worker,("variants","tracks","plans","errors","gaps"))
