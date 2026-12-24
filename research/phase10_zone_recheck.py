"""Kaggle CPU, 10.8-A. Independent no-command recheck of dual T4 samples."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from copy import copy

import numpy as np
import torch
from phase10_aff_capture import fixture, state, Observer, DATA, JOB, rig, filehash, wire, h, parallel
from phase10_zone_sweep import summaries, _evaluate
from phase10_zone_control import motion, evidence, query, view, Stop
from phase10_zone_search import propose,paths
from phase10_zone_net import Proposal


def checkpoints():
    models={}
    for name,expected in DATA['trained'].items():
        path,=Path('/kaggle/input').rglob(name+'-1.pt')
        assert filehash(path)==expected
        item=torch.load(path,map_location='cpu',weights_only=True)
        assert item['epoch']==30
        model=Proposal(name[5:-4])
        model.load_state_dict(item['model'],strict=True)
        models[name]=model.eval().requires_grad_(False)
    return models


def preview(args,item,models):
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
    summary=dict(seed=s,split=item['split'],parent_hash=parent,issued=0)
    try:
        pack,clouds,bound,_=evidence(t,r,s,pkt)
    except Stop as e:
        assert np.array_equal(state(t),x0)
        return [dict(summary,status=str(e))],[],[]
    ctx=query(agent,pack,clouds)
    robot=motion.fb.Robot.read(t)
    rows=[]
    limits=[]
    commands={}
    for name,net in models.items():
        start=perf_counter()
        delta=propose(net.kind,ctx,32,803+s,net)
        branch=list(paths(ctx,robot,motion,net.kind,delta))
        generation=(perf_counter()-start)*1000
        cache={}
        part=[]
        for i,(d,u) in enumerate(zip(delta,branch,strict=True)):
            key=sha256(d.tobytes() if u is None else u.tobytes()).hexdigest()
            if key not in cache:
                log=dict(eligible=0,gate='no_route',preview_ms=0.,issued=0)
                if u is not None:
                    with patch.object(motion,'envelope',lambda _:bound):
                        _evaluate(p,motion,robot,u,pkt,bound,log)
                    commands[key]=u
                cache[key]=log
            part.append(dict(seed=s,method=name,index=i,fingerprint=key,delta=d.tolist(),
                             elapsed_ms=(perf_counter()-start)*1000,**cache[key]))
        limits.extend(summaries(part,name,s,generation))
        rows.extend(part)
    assert np.array_equal(state(t),x0)
    path=h.OUT/f'shadow-{s}.npz'
    np.savez_compressed(path,**commands)
    return [dict(summary,status='evaluated',commands=len(commands),sha=filehash(path))],rows,limits


def worker(index):
    torch.set_num_threads(1)
    models=checkpoints()
    tables=[[],[],[]]
    with rig() as args:
        for item in DATA['shadow'][index::3]:
            with patch.object(args[0],'d',copy(args[0].d)):
                for out,batch in zip(tables,preview(args,item,models),strict=True):
                    out.extend(batch)
    return tables


if __name__=='__main__':
    start=perf_counter()
    parallel(worker,('parents','proposals','budgets'))
    (h.OUT/'runtime.json').write_bytes(wire(dict(job=JOB,spec=filehash(Path('allocation.json')),
          wall=perf_counter()-start,issued=0,weights=DATA['trained'])))
