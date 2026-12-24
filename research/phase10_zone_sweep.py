"""Command-free proposal and trajectory comparisons on explicitly reserved development scenes."""
import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.distance import pdist
from phase09_pitch_yblind import _evaluate, margins
from phase10_aff_capture import fixture, state, Observer, DATA, rig, filehash, wire, h
from phase10_zone_control import query, evidence, motion, view, Stop, candidate
from phase10_zone_net import PROPOSALS,SCALE
from phase10_zone_search import paths,propose,load_models,evaluate,budgeted,forward_input,quintic
from phase10_zone_route import Knots,splice,ROUTES


def checkpoint():
    path,=Path('/kaggle/input').rglob('spatial.pt')
    models=load_models(path,DATA['weights'])
    weights=torch.load(path,map_location='cpu',weights_only=True)['weights']
    for k in ('bc','act','diffusion','graph_diffusion','residual'):
        model=Knots(k)
        model.load_state_dict(weights['route_'+k])
        models['route_'+k]=model.eval().requires_grad_(False)
    return models


def broad(p,bound,offset):
    mj,m,source,_,(qa,_,lo,hi)=p.empty
    d=copy.copy(source)
    ids=motion.fb.old.robot_ids(m)
    ids=ids[m.geom_bodyid[ids]!=m.body("base").id]
    def edge(a,b):
        for q in np.linspace(a,b,1+max(1,int(np.ceil(max(abs(a-b))/.05)))):
            if not np.all((lo<=q)&(q<=hi)):
                return False
            d.qpos[qa]=q+offset
            if not np.all((lo<=d.qpos[qa])&(d.qpos[qa]<=hi)):
                return False
            mj.mj_fwdPosition(m,d)
            left,right,_=margins(d.geom_xpos[ids],d.geom_xmat[ids].reshape(-1,3,3),m.geom_aabb[ids],*bound)
            if d.ncon or d.warning.number.any() or not np.all(np.minimum(left,right)>.008):
                return False
        return True
    return edge


@torch.no_grad()
def route(k,ctx,robot,planner,delta,models,edge):
    if k=='quintic':
        return quintic(robot,delta,motion)
    mid=[]
    if k!='rrt_connect':
        x,n,e,xyz=forward_input(ctx,1)
        normalized=torch.as_tensor(delta[None]/np.asarray(SCALE),dtype=torch.float32)
        model=models['route_'+('bc' if k=='learned_rrt' else k)]
        mid=model(x,normalized,(n,e,xyz)).numpy().reshape(3,5)*SCALE
    # Knots live in command coordinates. Avoid adding the measured servo offset twice.
    start=SimpleNamespace(q=robot.ctrl,ctrl=robot.ctrl)
    return splice(motion,start,mid,delta,planner,edge,k in ('rrt_connect','learned_rrt'))


def summaries(rows,kind,seed,ms):
    for limit in (4,8,16,32):
        part=rows[:limit]
        valid=[r for r in part if r['eligible']]
        unique={r['fingerprint'] for r in part}
        xyz=np.array([r['delta'] for r in part])
        hits=[r['elapsed_ms'] for r in valid]
        yield dict(seed=seed,method=kind,k=limit,n=len(part),unique=len(unique),
                   distinct_valid=len({r['fingerprint'] for r in valid}),
                   mean_spread_rad=pdist(xyz).mean(),valid=len(valid),first_ms=min(hits,default=None),
                   in_one_second=int(any(x<=1000 for x in hits)),generation_ms=ms,
                   elapsed_ms=part[-1]['elapsed_ms'])


def trial(args,item,models):
    t,r,p,_=args
    s=item['seed']
    fixture(t,item)
    x0=state(t)
    parent=sha256(x0.tobytes()).hexdigest()
    assert parent==item['parent']
    agent=Observer(*args,s)
    agent.configure('G')
    pkt,(_,status)=view.observe(t,r,s,0)
    agent.views.append(dict(top=status))
    try:
        pack,clouds,bound,_=evidence(t,r,s,pkt)
    except Stop as e:
        return [dict(seed=s,action='evidence',node=0,parent=-1,gate=str(e))],[],[],[]
    ctx=query(agent,pack,clouds)
    robot=motion.fb.Robot.read(t)
    edge=broad(p,bound,robot.q-robot.ctrl)
    tree=[]
    metrics=[]
    rows=[]
    routes=[]
    arrays={}
    def check(u):
        log=dict(eligible=0,gate='no_route',preview_ms=0.,issued=0)
        if u is not None:
            with patch.object(motion,'envelope',lambda _:bound):
                _evaluate(p,motion,robot,u,pkt,bound,log)
        return log
    for kind in PROPOSALS:
        start=perf_counter()
        deltas=propose(kind,ctx,32,803+s,models.get(kind))
        cmds=list(paths(ctx,robot,motion,kind,deltas))
        overhead=(perf_counter()-start)*1000
        cache={}
        part=[]
        for i,(delta,u) in enumerate(zip(deltas,cmds)):
            signature=sha256(delta.tobytes() if u is None else u.tobytes()).hexdigest()
            if signature not in cache:
                cache[signature]=check(u)
                if u is not None:
                    arrays[kind+str(i)]=u
            part.append(dict(seed=s,method=kind,index=i,delta=delta.tolist(),fingerprint=signature,
                        elapsed_ms=(perf_counter()-start)*1000,**cache[signature]))
        metrics.extend(summaries(part,kind,s,overhead))
        rows.extend(part)
        # Identical endpoint set and observed preview timings for each ordering.
        use=[i for i,u in enumerate(cmds) if u is not None]
        if not use:
            continue
        tic=perf_counter()
        pred=evaluate(models['sage'],ctx,[cmds[i] for i in use],
                      [candidate(p.empty,cmds[i][-1]) for i in use])
        rank_ms=(perf_counter()-tic)*1000
        options=[dict(delta=deltas[i],seconds=len(cmds[i])/30,prediction=v) for i,v in zip(use,pred)]
        for learned in (False,True):
            parent_id=-1
            elapsed=overhead+rank_ms*learned
            for rank,j,cost in budgeted(options,learned,32):
                i=use[j]
                row=part[i]
                eligible=row['eligible']
                elapsed+=row['preview_ms']
                node=len(tree)
                tree.append(dict(seed=s,parent=parent_id,node=node,action=kind+str(i),method=kind,
                             gate=row['gate'],cost=cost,p_gate=float(pred[j,0]),p_confirm=float(pred[j,1]),
                             learned=int(learned),rank=rank,ms=elapsed,eligible=eligible,issued=0))
                parent_id=node
                if eligible or row['gate']=='blind_zone':
                    break
    # Same fixed observation goal for every method, including an obstructed start.
    delta=np.array([ctx.preferred-robot.ctrl[0],0,0,0,0])
    for k in ROUTES:
        tic=perf_counter()
        u=route(k,ctx,robot,p,delta,models,edge)
        build_ms=(perf_counter()-tic)*1000
        if u is not None:
            arrays['route_'+k]=u
        routes.append(dict(seed=s,method=k,build_ms=build_ms,seconds=len(u)/30 if u is not None else None,
                           end_error_rad=max(abs(u[-1,:5]-robot.ctrl[:5]-delta)) if u is not None else None,
                           **check(u)))
    assert np.array_equal(state(t),x0)
    file=h.OUT/'proposals'/f'proposals-{s}.npz'
    file.parent.mkdir(exist_ok=True)
    np.savez_compressed(file,**arrays)
    checksum=filehash(file)
    for row in rows+routes:
        row.update(parent_hash=parent,sha=checksum)
    return tree,metrics,rows,routes


def sweep(index):
    torch.set_num_threads(1)
    models=checkpoint()
    tables=[[],[],[],[]]
    with rig() as args:
        for item in DATA['shadow'][index::3]:
            with patch.object(args[0],'d',copy.copy(args[0].d)):
                for out,values in zip(tables,trial(args,item,models),strict=True):
                    out.extend(values)
    return tables
