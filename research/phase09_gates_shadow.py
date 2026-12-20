"""Sensor-gate interventions only. No access to a robot actuator."""
from copy import copy
import inspect
import json
from time import perf_counter

import cv2
import numpy as np
import torch

import phase09_sight as sight
from phase09_gates_probe import bins, cam, h, parallel, rig, layout, fixtures, policy, detect, unknown, bin_metrics

NEG=("obstacle","partial","multiple","unknown","same_color","occupied","noise","missing","extrinsic","self_hide")
RULES={"baseline":{},**{f"p{p}":{"p":p/100} for p in (60,70,75,80,90)},
       **{f"n{n}":{"n":n} for n in (1,2,3,5)},**{f"rim{r}":{"rim":r/100} for r in (80,85,90,95,96)},
       "floor90":{"floor":.90},"no_front":{"front":False},"orphan_off":{"orphan":"all"},
       "one_pixel":{"orphan":"one"},"islands":{"orphan":"islands"},"far":{"orphan":"far"},
       "no_count":{"count":False},"no_height":{"height":False},"no_halo":{"halo":False},
       "no_track":{"track":False},"no_identity":{"identity":False},"no_destination":{"dest":False},
       "no_uncertainty":{"ignore":True}}


def shadow(batch,p=.75,n=3,rim=.96,floor=.96,front=True,orphan="strict",count=True,
           height=True,halo=True,track=True,identity=True,dest=True,ignore=False):
    history=policy.Tracker()
    for _,_,_,objects,_,_,_ in batch[:n]:
        items=[copy(o) for o in objects]
        for a in items:
            a.streak=1
            a.status=("occluded" if halo and a.blocked else
                      "uncertain" if not ignore and (a.uncertainty_mm is None or a.uncertainty_mm>10 or a.confidence<p) else
                      "height_mismatch" if height and a.bad_height else "visible")
        history.update(items)
    good=None
    for b,status,info,*_ in batch[:2]:
        if b is not None and info and info["rim"]>=rim and info["floor_frac"]>=floor and info["floor_area"]>=.8 and (
                not info["occluder"] and info["raised"]<2 and info["radius_ok"]):
            good=b
            break
    _,_,_,_,num,area,far=batch[n-1]
    orphan_ok={"all":True,"one":num<=1,"islands":area<5,"far":far,"strict":num==0}[orphan]
    blocks=[x for x in items if x.class_name=="block"]
    if not identity:
        blocks=[x for x in items if x.role!="destination"]
    reasons=[]
    if good is None:
        reasons.append("bin")
    if not orphan_ok:
        reasons.append("orphan")
    if count and len(items)!=2:
        reasons.append("count")
    if dest and good is not None and not any(x.class_name==good.name for x in items):
        reasons.append("destination")
    reasons.extend(a.status for a in items if a.status!="visible")
    if len(blocks)!=1:
        reasons.append("identity")
    for a in blocks:
        if track and a.streak<n:
            reasons.append("track")
        if front and not a.confirmed:
            reasons.append("front")
    return "|".join(sorted(set(reasons)))


def make_scene(t,scene,s,case):
    t.configure(s,False)
    parts=scene.props(cam.scene.prop)
    if case in ("multiple","same_color","unknown","obstacle"):
        name={"unknown":"cross","multiple":"second_block","same_color":"brick","obstacle":"can"}[case]
        parts.append(cam.scene.prop(name,[.28,.065],0 if case=="same_color" else 3))
    if case=="occupied":
        parts.append(cam.scene.prop("second_block",scene.dest[:2],2))
    t.place(parts)
    if case=="occupied":
        t.d.joint("second_block_free").qpos[2]=.018
        t.mj.mj_forward(t.m,t.d)


def data_for(t,r,s,i,case):
    data,refs=t.snapshot(r,s,i,.0015 if case=="noise" else .00015)
    z,c=data["top"]
    if case=="partial":
        y,x=np.indices(z.shape)
        rays=c.rays(np.c_[x.ravel(),y.ravel()]).reshape(*z.shape,3)
        dep=(.14-c.origin[2])/rays[...,2]
        hit=(c.origin+rays*dep[...,None])[...,1]<-.22
        z[hit]=np.minimum(z[hit],dep[hit])
    if case=="missing":
        z[:,::5]=refs["top"][:,::5]
    if case=="extrinsic":
        c.origin[0]+=.035
    return data,refs


def observe(data,refs,model):
    items,n=detect(data,refs,model)
    b,status,info=bin_metrics((data,refs))
    orphan=unknown(data,refs,items)
    nc,_,stats,_=cv2.connectedComponentsWithStats(orphan.astype(np.uint8),8)
    area=max(stats[1:,4],default=0)
    xyz,_,_=bins.cloud((data,refs))
    block=[a for a in items if a.class_name=="block"]
    far=not n
    if n and len(block)==1:
        # Only the estimated vertical approach corridor. Never infer free space from this.
        far=bool(np.min(np.linalg.norm(xyz[orphan,:2]-block[0].position[:2],axis=1))>.06)
    for x in items:
        x.blocked=x.status=="occluded"
        x.bad_height=False
        if x.class_id>=0:
            nominal=policy.cat.PARTS[x.class_id].height_mm
            x.bad_height=abs(1000*x.top[2]-nominal)>.16*nominal+1
    return (b,status,info,items,n,area,far)


def worker(index):
    torch.set_num_threads(1)
    records,views=[],[]
    rows=[(row,"old") for row in fixtures()]
    from phase09_sight_protocol import START,layout as generate
    from unittest.mock import patch
    for i,case in enumerate(NEG):
        for j in range(4):
            s=3910000+i*100+j
            with patch.dict(START,{"narrow":s}):
                scene=generate("narrow",s)
            if case=="self_hide":
                from dataclasses import replace
                scene=replace(scene,dest=(.211,-.048+.002*j,0.))
            rows.append((dict(seed=s,case=scene),case))
    with rig() as (t,r,p,model):
        for row,case in rows[index::3]:
            s=int(row["seed"])
            scene=layout(row) if case=="old" else row["case"]
            make_scene(t,scene,s,case)
            packets=[data_for(t,r,s,i,case) for i in range(5)]
            batch=[observe(*packet,model) for packet in packets]
            for name,kwargs in RULES.items():
                why=shadow(batch,**kwargs)
                records.append(dict(seed=s,case=case,rule=name,reject=why,approve=int(not why),
                                    orphan=batch[2][4],max_component=batch[2][5],far=int(batch[2][6])))
            if case=="old":
                keys=("top","front","wrist","minus","plus")
                packs=sight.acquire(t,r,s,0,keys,(packets[0],batch[0][:2]))
                for name,comb in {**sight.SETS,"all":keys}.items():
                    tic=perf_counter()
                    result,details=sight.fuse(packs,comb)
                    details["fusion_ms"]=1000*(perf_counter()-tic)
                    views.append(dict(seed=s,method=name,**details,cloud_points=sum(len(packs[k][2]) for k in comb),
                                   blocked=sum(packs[k][3] for k in comb),top=batch[0][1]))
            assert t.d.time==0
            print("DONE",s,flush=True)
    if index==0:
        (h.OUT/"runtime.json").write_text(json.dumps(dict(rules=RULES,mujoco=t.mj.__version__,negative=NEG,dispatch=False)))
    return records,views


if __name__=="__main__":
    parallel(worker,("shadow","views"))
