"""Independent support-plane witnesses. No simulator pose is fed back to the planner."""
from copy import copy
from time import perf_counter
from unittest.mock import patch
import json

import numpy as np
import torch

from phase09_gates_paths import (h,fixtures,layout,parallel,rig,Classical,Record,measure,cam,
                                  old,vertices,motion,Sight,pack)
import phase09_place_motion as placement
from phase09_sight_protocol import layout as legacy

SIGNS=np.indices((2,2,2)).reshape(3,-1).T*2-1


def support_trace(t,seed,path,b,pl=None):
    """Conservative witness per interval. Support in a tested direction bounds the true separation."""
    tic=perf_counter()
    m=t.m
    d=copy(t.d)
    ids=old.robot_ids(m)
    parts=t.geoms[b.name]
    local=[vertices(m,int(g)) for g in ids]
    axes,width=motion.support(b)
    world=np.vstack([vertices(m,int(g))@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for g in parts])
    true_bound=(world[:,:2]@axes).max(0)
    # Sample 600 Hz. Bound displacement between samples by per-joint angle
    # change times a conservative upper bound on arm reach, including payload.
    q=np.vstack([path[0],np.concatenate([np.linspace(a,z,21)[1:] for a,z in zip(path,path[1:])])])
    arc=1.2*np.r_[0,abs(np.diff(q,axis=0)).sum(1)]
    pad=pl.pad_margin if pl else .008
    group="carry" if pl else "approach"
    values=[]
    zeros=0
    for i,state in enumerate(q):
        d.qpos[t.qa]=state
        t.mj.mj_fwdPosition(m,d)
        rot=d.geom_xmat[ids].reshape(-1,3,3)
        origin=d.geom_xpos[ids]
        bds=m.geom_aabb[ids]
        c=origin+np.einsum("ijk,ik->ij",rot,bds[:,:3])
        e=np.einsum("ijk,ik->ij",abs(rot),bds[:,3:])
        # Broad phase only skips links already certified by a lower bound.
        clearance=np.maximum(c[:,2]-e[:,2]-b.height-pad,((c[:,:2]-b.center)@axes-e[:,:2]@abs(axes)-width-.012-(pad if pl else 0)).max(1))
        cand=np.flatnonzero(clearance<.045)
        detail=[]
        for j in cand:
            g=int(ids[j])
            pts=local[j]@rot[j].T+origin[j]
            detail.append((m.body(int(m.geom_bodyid[g])).name,pts,pad,g))
        if pl:
            hand=d.body("gripper")
            R=hand.xmat.reshape(3,3)
            payload=hand.xpos+R@pl.local+(SIGNS*pl.half)@(R@pl.rotation).T
            detail.append(("payload",payload,pl.payload_margin,None))
        # 45mm is a ceiling on reported lower bounds, never a synthetic distance.
        best=.045
        truth=np.inf
        limiting="broad"
        hit=-1
        for name,pts,margin,geom in detail:
            support=(pts[:,:2]@axes).min(0)
            sep=max(pts[:,2].min()-b.height-margin,
                    (support-b.center@axes-width-.012-(margin if pl else 0)).max())
            actual=max(pts[:,2].min()-world[:,2].max(),(support-true_bound).max())
            if sep<best:
                best,limiting,hit=sep,name,geom
            truth=min(truth,actual)
        check=None
        if i%20==0 and hit is not None and hit>=0:
            check=min(t.mj.mj_geomDistance(m,d,hit,int(k),1.,np.zeros(6)) for k in parts)
            zeros+=int(check==0 and truth>0)
        values.append((i,limiting,best,truth,arc[i],check))
    j=min(range(len(values)),key=lambda j:values[j][2]-values[j][4])
    item=values[j]
    return dict(seed=seed,stage=group,link=item[1],time=j/600,
                geom_bound_mm=1000*min(v[3] for v in values),sensor_bound_mm=1000*min(v[2] for v in values),
                interval_bound_mm=1000*(item[2]-item[4]),invalid_zeros=zeros,poses=len(values),
                positive=int(item[2]>item[4]),ms=1000*(perf_counter()-tic)),[
        dict(seed=seed,stage=group,sec=i/600,link=name,bound_mm=1000*val,arc_mm=1000*dr,
             geom_mm=1000*check if check is not None else "") for i,name,val,gt,dr,check in values[::20]]


def worker(i):
    torch.set_num_threads(1)
    rows,events,summary,samples,lower=[],[],[],[],[]
    with rig() as args:
        t,r,p,model=args
        cases=[x for x in fixtures() if x["reason"] in ("plan_budget","approach_initial_interference")]
        for x in cases[i::3]:
            s=int(x["seed"])
            a=Classical(*args,s)
            a.connect("fsm","fsm",None,None,None)
            a.tape=Record(t,a)
            a.row,a.log={},[]
            store=[]
            def check(p,state,commands,items):
                if not store:
                    store.append(np.vstack([state.q,commands]))
                return safe(p,state,commands,items)
            safe=motion.fb.safe
            with patch.object(motion.fb,"safe",check):
                row,ev=measure(a,layout(x),x["group"],"sweep")
            assert row["reason"]==x["reason"]
            rows.append(row)
            events.extend(ev)
            pl=a.guard.instance
            if pl is not None:
                path,u,_=pl.generate("B",s)
                assert path["status"]=="envelope"
                commands=np.vstack([pl.state.q,pl.state.q+u-pl.state.ctrl])
            else:
                commands=store[0]
            result,trace=support_trace(t,s,commands,pl.bin if pl else a.first,pl)
            samples.extend(trace)
            summary.append(result)
        for s in (3141007,3141009,3141011,3141013)[i::3]:
            a=Sight(args,s,"E")
            original=placement.check
            def monitor(pl,b,state,u,stage):
                result=original(pl,b,state,u,stage)
                if stage=="lower" and result[0]=="link":
                    for j,cmd in enumerate(u):
                        q=cmd+state.q-state.ctrl
                        pos,c,e,_=pl.boxes(q)
                        margin=.008+b.uncertainty
                        for g in pl.robot[~pl.mount]:
                            pts=placement.points_for(pl.p,g)@p.d.geom_xmat[g].reshape(3,3).T+p.d.geom_xpos[g]
                            if pts[:,2].min()<b.height+margin and not motion.link_clear(pts,b,margin):
                                lower.append(dict(seed=s,stage=stage,sec=j/30,link=p.m.body(int(p.m.geom_bodyid[g])).name,
                                        bin=b.name,z_min_mm=1000*pts[:,2].min(),z_gate_mm=1000*(b.height+margin)))
                                return result
                return result
            with patch.object(placement,"check",monitor):
                row,ev=measure(a,legacy("narrow",s),"narrow","lower")
            rows.append(row)
            events.extend(ev)
    if i==0:
        (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,reach_bound_m=1.2,dispatch="baseline")))
    return rows,events,summary,samples,lower


if __name__=="__main__":
    parallel(worker,("trials","events","witness","sweep","lower"))
    pack()
