"""Request cameras on demand, before any reference branch exists. No motion API."""
from pathlib import Path
from time import perf_counter
import copy
import json
import numpy as np
import joblib
import torch
from tqdm import tqdm
import phase10_aff_capture as capture
from phase10_aff_capture import JOB, DATA, h, wire, filehash, ledger, rig, parallel, state
from phase10_aff_views import ACTIONS, OFFSETS, inspect, describe, view
from phase10_aff_decide import Reply, predict, sequential


def active(t,r,model,seed,card):
    x0=state(t)
    start=perf_counter()
    first,(_,status)=view.observe(t,r,seed,0)
    robot=(t.d.qpos[t.qa].copy(),t.d.qvel[t.va].copy(),t.d.ctrl[t.ua].copy(),
           t.tcp().copy(),t.d.body('gripper').xquat.copy())
    x=describe(robot,first,status)
    p=predict(card['success'],x[None],DATA['method'])[0]
    cache={}
    log=[]
    def request(j):
        a=ACTIONS[j]
        keys=['top'] if a=='top' else ['top','minus','plus']
        if a in ACTIONS[4:]:
            keys.append(a)
        for k in keys:
            if k in cache:
                continue
            tic=perf_counter()
            with view.shift(t,OFFSETS.get(k,0.)):
                if k=='wrist_support':
                    packet,info=view.wrist(t,r,seed,1),(None,'support_view')
                else:
                    packet,info=view.observe(t,r,seed,1)
                cloud,n=view.points(packet)
                cache[k]=(packet,info,cloud,n,1000*(perf_counter()-tic))
        result=inspect(t,r,model,seed,cache,a,status)
        log.append(result)
        hidden=cache[result['selected'] or 'top'][3]/49152
        center=result['bin_xy']
        return Reply(j,result['reason'],bool(result['confirmed']),bool(result['found']),
                     float(result['uncertainty'] or 0),hidden,tuple(center) if center is not None else ())
    path,why,forecast=sequential(card,x,status,p,'E',request)
    assert np.array_equal(x0,state(t)) and t.d.time==0
    return dict(result=why,sequence='|'.join(ACTIONS[a.action] for a in path),
                views='|'.join(cache),requests=len(log),ms=1000*(perf_counter()-start),dispatch=0,
                forecast=wire(forecast).decode(),features=wire(x).decode()),log


def worker(i):
    torch.set_num_threads(1)
    ledger.ROOT=Path('/kaggle/temp/aff')
    path,=Path('/kaggle/input').rglob('affordance.joblib')
    assert filehash(path)==DATA['weight']
    card=joblib.load(path)
    tables=[[],[],[],[],[]]
    with rig() as args:
        t,r,_,model=args
        if not i:
            (h.OUT/'runtime.json').write_bytes(wire(dict(job=JOB,weight=filehash(path),policy=ledger.policy.DEPTH_SHA,
                mujoco=t.mj.__version__,dt=t.m.opt.timestep,numpy=np.__version__,spec=filehash(Path('allocation.json')),
                candidates=ACTIONS)))
        for rec in tqdm(DATA['jobs'][JOB][i::3],disable=i!=0,desc='실시간 선택 및 비교',mininterval=5):
            scene=capture.fixture(t,rec)
            with capture.patch.object(t,'d',copy.copy(t.d)):
                result,log=active(t,r,model,rec['seed'],card)
            # The environment label is used only after action selection has terminated.
            score=capture.verdict(log[-1],scene,'base') if log else {'destination':0,'success':0,'wrong':0}
            tables[4].append(dict(seed=rec['seed'],**result,**score))
            if JOB!='aff-live':
                rows,angles,base,bill=capture.checkpoint(args,rec)
                for dst,batch in zip(tables[:4],[rows,angles,base,[bill]]):
                    dst.extend(batch)
            h.write('progress'+str(i)+'.csv',tables[4])
    return tables


if __name__=='__main__':
    start=perf_counter()
    parallel(worker,('actions','previews','baseline','receipts','live'))
    path=h.OUT/'runtime.json'
    path.write_bytes(wire(dict(json.loads(path.read_bytes()),wall=perf_counter()-start)))
