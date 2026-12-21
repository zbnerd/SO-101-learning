"""10.2/10.4. Private, stationary MuJoCo renders. Labels never enter the controller."""
from pathlib import Path
import json
from hashlib import sha256
import os
import numpy as np
import cv2
import torch
import phase09_four as four
from phase09_gates_probe import rig, layout, cam, h, parallel, bins
from phase09_sight import shift
from phase09_active import hide_robot

CLASSES=("block","round_bin","square_bin","arm","gripper","obstacle")
ROOT=Path("/kaggle/working/rpl_masks")
PLAN=json.loads(Path("allocation.json").read_text())


def put(kind,name,**a):
    d=ROOT/kind
    d.mkdir(exist_ok=True,parents=True)
    p=d/(name+".npz")
    tmp=p.with_suffix(".partial")
    if p.exists():
        raise FileExistsError(p)
    with tmp.open("xb") as f:
        np.savez_compressed(f,**a)
    tmp.rename(p)
    return sha256(p.read_bytes()).hexdigest()


def capture(t,r,scene,row,objects,dy,blank,version):
    seed=row["seed"]
    with shift(t,dy):
        rgb,z,c,ids=four.sense(t.mj,t.m,t.d,t.opts,r,"top",True)
        with hide_robot(t):
            *_,clear=four.sense(t.mj,t.m,t.d,t.opts,r,"top",True)
    uid=f"{seed}-{version}"
    m=t.m
    robot=m.body_rootid[m.geom_bodyid]==m.body("base").id
    hand=np.arange(m.nbody)==m.body("gripper").id
    for _ in range(m.nbody):
        hand|=hand[m.body_parentid]
    fingers=hand[m.geom_bodyid]
    extras=objects[2:]
    groups=[t.geoms["block"],t.geoms["round_bin"],t.geoms["square_bin"],
            np.flatnonzero(robot&~fingers),np.flatnonzero(robot&fingers),
            t.geoms[extras[0]["name"]] if extras else []]
    masks=np.stack([np.isin(ids,g) for g in groups])
    assert masks.sum(axis=0).max()==1 and np.isfinite(z).all()
    dest=masks[1]|masks[2]
    unobstructed=np.stack([np.isin(clear,g) for g in groups[:3]])
    xyz,_,_=bins.cloud(({"top":(z,c)},{"top":blank}))
    floor=dest&(xyz[...,2]<.02)
    rim=dest&(xyz[...,2]>.038)
    # Planar support proxy only. No collision or stability label is inferred.
    support=cv2.erode(floor.astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
    box=[]
    for mask in masks:
        y,x=np.where(mask)
        box.append([x.min(),y.min(),x.max()+1,y.max()+1] if x.size else [-1]*4)
    sensor=put("sensor",uid,rgb=rgb,depth=z,blank=blank,calibration=np.r_[c.origin,c.rotation.ravel(),c.fovy],
               joints=t.d.qpos[t.qa])
    label=put("teacher",uid,masks=masks,boxes=np.asarray(box),rim=rim,floor=floor,support_proxy=support,
              arm_hidden=unobstructed&~masks[:3],classes=CLASSES,
              pose=np.array([np.r_[t.d.body(n).xpos,t.d.body(n).xquat] for n in ("block",scene.shape)]),
              scale=[x["scale"] for x in objects],object_names=[x["name"] for x in objects])
    small=cv2.resize(masks[0].astype("uint8"),(128,96),interpolation=cv2.INTER_NEAREST)
    return dict(**row,mujoco=t.mj.__version__,uid=uid,offset=dy,sensor=sensor,teacher=label,shape=scene.shape,
                px=int(masks[0].sum()),small_px=int(small.sum()),bin_px=int(dest.sum()),arm_px=int(masks[3].sum()),
                hand_px=int(masks[4].sum()),obstacle_px=int(masks[5].sum()),rim_px=int(rim.sum()),
                hidden=int((unobstructed[0]&~masks[0]).sum()),commands=0)


def worker(i):
    torch.set_num_threads(1)
    out=[]
    with rig() as (t,r,_,model):
        views=(0.,-.085,.085)
        for j,row in enumerate(PLAN["jobs"]["masks"][i::3]):
            s=row["seed"]
            scene=layout(row)
            rng=np.random.default_rng(s+341)
            t.configure(s,s%5!=0)
            objects=scene.props(cam.scene.prop)
            if s%5:
                for obj in objects:
                    obj.update(material=rng.choice(["gloss","cloth"]),color=int(rng.integers(7)),
                               scale=float(rng.uniform(.9,1.03)))
                objects[0]["angle"]=float(rng.uniform(-np.pi,np.pi))
            if s%3==1:
                # Optional distractor with clearance from both tabletop objects.
                for p in rng.uniform([.05,-.18],[.28,.18],(32,2)):
                    if np.linalg.norm(p-scene.cube[:2])>.065 and np.linalg.norm(p-scene.dest[:2])>.18:
                        objects.append(cam.scene.prop("can",p,int(rng.integers(7))))
                        break
            blank=[]
            for dy in views:
                with shift(t,dy):
                    blank.append(four.sense(t.mj,t.m,t.d,t.opts,r)[1])
            t.place(objects)
            for k,dy in enumerate(views):
                out.append(capture(t,r,scene,row,objects,dy,blank[k],k))
            if j%10==0:
                print("MASK",i,j+1,len(out),flush=True)
    return (out,)


if __name__=="__main__":
    parallel(worker,("masks",))
    import csv
    rows=list(csv.DictReader((h.OUT/"masks.csv").open()))
    assert len(rows)==len(set(x["uid"] for x in rows))==720
    for kind in ("teacher","sensor"):
        for row in rows:
            assert row[kind]==sha256((ROOT/kind/(row["uid"]+".npz")).read_bytes()).hexdigest()
    info=dict(classes=CLASSES,views=len(rows),mujoco=rows[0]["mujoco"],shape=[192,256],
              size=sum(p.stat().st_size for p in ROOT.rglob("*.npz")),verified=True)
    (ROOT/"masks_info.json").write_text(json.dumps(info))
    print(info)
