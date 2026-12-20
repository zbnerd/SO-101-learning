"""Read-only 9x TAMP geometry study. Diagnostic scores only after all sensor queries."""
from dataclasses import replace
from time import perf_counter
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json
import sys
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import phase09_tamp as tamp
from phase09_pitch_sensing import packet,scene_from,ik
from phase09_pitch_xshape import AX,METHODS,estimates,screen,approach
from phase09_gates_graph import fixture,oracle,sense,ortho
from phase09_gates_probe import cam,rig,parallel,h,bins,policy
from phase09_gates_ledger import episode
from phase09_expert import wire,verify,filehash
from phase09_active import hide_robot
from phase09_feedback import scenes,h as ref

JOB=sys.argv[1]
PLAN=json.loads(Path("allocation.json").read_text())


def boundary(t,name,center):
    """Analytic horizontal support of each physical primitive, relative to its tracked center."""
    directions=np.column_stack((AX,np.zeros(len(AX))))
    m,d=t.m,t.d
    g=t.mj.mjtGeom
    parts=[]
    for i in t.geoms[name]:
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        typ=m.geom_type[i]
        v=directions@d.geom_xmat[i].reshape(3,3)
        a,b,c=m.geom_size[i]
        if typ==g.mjGEOM_BOX:
            size=abs(v)@m.geom_size[i]
        elif typ==g.mjGEOM_CYLINDER:
            size=a*np.linalg.norm(v[:,:2],axis=1)+b*abs(v[:,2])
        elif typ==g.mjGEOM_SPHERE:
            size=a
        elif typ==g.mjGEOM_CAPSULE:
            size=a+b*abs(v[:,2])
        elif typ==g.mjGEOM_ELLIPSOID:
            size=np.linalg.norm(v*m.geom_size[i],axis=1)
        else:
            origin,half=m.geom_aabb[i].reshape(2,3)
            size=abs(v)@half+v@origin
        parts.append(AX@(d.geom_xpos[i,:2]-center)+size)
    return np.max(parts,axis=0)


def prior(root,frames,request):
    def last(channel,kind):
        rows=[json.loads(x) for x in (root/(channel+".jsonl")).read_text().splitlines()]
        return [r["data"] for r in rows if r["kind"]==kind][-1]
    obs=last("sensor","observation")
    graph=last("plans","graph")
    assert tuple(graph["request"])==request
    x=graph["scene"]
    b,why=bins.destination(frames)
    valid=(why=="clear" and not obs["orphan"] and len(x["objects"])==len(obs["objects"])-1
           and all(sum(y["kind"]==key for y in x["objects"])==request.count(key) for key in set(request)))
    return scene_from(x,b.center if b else (),valid)


def study(args,seed,level,old):
    t,r,p,model=args
    tic=perf_counter()
    props=fixture(seed,level)
    fp=sha256(wire(props)).hexdigest()
    t.configure(seed,False)
    t.place(props)
    db=episode(JOB,seed,fp,"diagnostic" if old else "test","query")
    mj,m,_,_,(qa,ua,*_)=p.empty
    scenes.reset(mj,m,p.d,qa,ua,ref.sample(0,"empty"))
    rights={"block","can","brick"}
    request=("block","brick") if level==7 else ("block","block") if level==8 else ("block",)
    if old is not None:
        meta=verify(old)
        assert meta["scene"]==fp
        db.meta.update(source_episode=meta["id"],source_manifest=filehash(old/"manifest.json"))
        source=old
    else:
        observed=sense(t,r,model,seed,rights,request,db)
        source=db.tmp
    with np.load(source/"sensor/depth2.npz") as data:
        frames=packet(data)
        if old is not None:
            observed=prior(old,frames,request)
        xyz=bins.cloud(frames)[0]
        (depth,cal)=frames[0]["front"]
        front=policy.cloud((None,depth,None,frames[1]["front"],cal))
        supports={m:{} for m in METHODS}
        features={}
        for x in observed.objects:
            pts=xyz[data["mask"+x.key]]
            nearby=front[(np.linalg.norm(front[:,:2]-x.position,axis=1)<x.radius+x.uncertainty+.004)
                         &(front[:,2]>.002)&(front[:,2]<x.height+.006)]
            for method,rad,info in estimates(x,pts,nearby):
                supports[method][x.key]=rad
                features[method,x.key]=info
                db.event("observation",channel="sensor",object=x.key,method=method,support=rad,**info)
    pos={x.key:x.position for x in observed.objects}
    outcomes,metrics,tests=[],[],[]
    memo=ik(p,db)
    base_blockers=tamp.blockers
    def search(scene,key,channel):
        def log(kind,parent=None,**kw):
            return db.event(kind,parent,channel=channel,method=key,**kw)
        log("graph",scene=scene.graph(),request=request)
        out=tamp.search(scene,memo,log,"P4","F",16)
        success=bool(out.pop("plan"))
        outcomes.append(dict(seed=seed,level=level,scene=fp,method=key,found=int(success),
                         verified=int(scene.verified),issued=0,**out))
    for key in METHODS:
        weights=supports[key]
        adjusted=tuple(replace(x,radius=weights[x.key].max()) for x in observed.objects)
        with patch.object(tamp,"blockers",screen(base_blockers,weights,pos,key)):
            search(replace(observed,objects=adjusted),key,"plans")
    # All grades, pair matches and Oracle queries below are private diagnostic labels.
    truth=oracle(props,t,request,rights)
    memo=ik(p,db)
    search(truth,"Oracle","truth")
    ids=ortho(t,r)
    db.arrays("truth","seg0",ids=ids,qpos=t.d.qpos)
    with hide_robot(t):
        without_arm=ortho(t,r)
    db.arrays("truth","arm_off",ids=without_arm)
    if observed.objects:
        cost=cdist(list(pos.values()),[o.position for o in truth.objects])
        meshes={}
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]>.04:
                continue
            x=observed.objects[i]
            obj=truth.objects[j]
            name=props[int(obj.key.removeprefix("oracle"))]["name"]
            actual=boundary(t,name,x.position)
            count=int(np.isin(ids,t.geoms[name]).sum())
            clear=int(np.isin(without_arm,t.geoms[name]).sum())
            arm_loss=1-count/clear if clear else None
            meshes[x.key]=actual
            for key in METHODS:
                rad=supports[key][x.key]
                err=rad-actual
                metrics.append(dict(seed=seed,level=level,method=key,key=x.key,name=name,pred=x.kind,
                     xy_mm=1000*cost[i,j],angle=obj.yaw,visible=int(x.visible),confidence=x.confidence,
                     visible_pixels=count,without_arm_pixels=clear,self_hidden=arm_loss,nominal_mm=obj.radius*1000,
                     truth_mm=actual.max()*1000,error_mm=1000*(rad.max()-actual.max()),
                     worst_mm=1000*err.min(),coverage=(err>=-1.e-8).mean(),
                     **features[key,x.key]))
        for x in observed.objects:
            for other in observed.objects:
                if x==other or other.key not in meshes:
                    continue
                for axis in range(4):
                    yaw=x.yaw+axis*np.pi/2
                    def gap(rad):
                        return 1000*approach(x.position,yaw,x,other,np.roll(rad,36))
                    real=gap(meshes[other.key])
                    for key in METHODS:
                        projected=gap(supports[key][other.key])
                        tests.append(dict(seed=seed,level=level,method=key,key=x.key,other=other.key,axis=axis,
                              actual_mm=real,estimate_mm=projected,err_mm=projected-real,
                              false_approve=int(projected>=0>real),false_reject=int(real>=0>projected),issued=0))
    assert t.d.time==0.
    db.event("evaluation",channel="labels",physics=None,wall_s=perf_counter()-tic)
    db.finish(frames=0,physics=0,mujoco=mj.__version__)
    print("DONE",seed,flush=True)
    return outcomes,metrics,tests


def worker(i):
    torch.set_num_threads(1)
    out=[[],[],[]]
    roots={int(p.name.split("-")[1]):p for p in h.INPUT.rglob("holdout-*-query") if p.is_dir()}
    if JOB=="x-shapes":
        assert len(roots)==110
    with rig() as args:
        for seed,level in PLAN["scenes"][i::3]:
            for rows,batch in zip(out,study(args,seed,level,roots[seed] if JOB=="x-shapes" else None)):
                rows.extend(batch)
        if not i:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB,mujoco=args[0].mj.__version__,
                allocation=filehash(Path("allocation.json")),dispatch=False)))
    return out


if __name__=="__main__":
    parallel(worker,("planning","geometry","clearance"))
    if JOB=="x-shapes":
        from phase09_pitch_xroll import worker as shadow
        parallel(shadow,("shadow",))
