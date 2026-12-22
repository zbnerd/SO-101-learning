"""Development only. Recheck and physically exercise eligible LOOK branches in isolated copies."""
import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from tqdm import tqdm
from phase10_aff_capture import (DATA, JOB, Observer, ledger, h, fixture, state, rig, Audit, sha256,
                                 wire, Stop, parallel, filehash, verdict)
from phase10_aff_views import view, inspect, previews, aligned, motion, describe


def trial(args,rec,scene,packet,choice,parent):
    t,r,_,model=args
    s=rec['seed']
    a=Observer(*args,s)
    a.configure('G')
    a.tape=ledger.Capture(t,a,ledger.episode(JOB,s,rec['scene'],rec['split'],choice['action']))
    a.tape.audit=Audit(t,scene.shape)
    a.go('OBSERVE')
    a.observed(frame=0)
    yaw=motion.yaw_path
    def path(q,angle):
        u=yaw(q,angle)
        if choice['shoulder']:
            u[:-7,1]+=motion.arm.ramp(len(u)-7)*choice['shoulder']
            u[-7:,1]+=choice['shoulder']
        return u
    assert sha256(state(t).tobytes()).hexdigest()==parent
    tic=perf_counter()
    data={}
    out=None
    with patch.object(t,'mj',a.tape),a.tape.observe(),patch.object(motion,'yaw_path',path):
        try:
            motion.turn(a,choice['yaw'],packet)
            start=perf_counter()
            p,info=view.observe(t,r,s,11)
            cloud,n=view.points(p)
            out=inspect(t,r,model,s,{'top':(p,info,cloud,n,1000*(perf_counter()-start))},'top',info[1])
            reason=out['reason']
            depth,cal=p[0]['top']
            r.update_scene(t.d,camera='top',scene_option=t.opts)
            data.update(depth=depth,rgb=r.render().copy(),reference=p[1]['top'],
                        calibration=np.r_[cal.origin,cal.rotation.ravel(),cal.fovy],
                        after=describe(a.robot(),p,info[1]),observed=wire(out))
        except Stop as exc:
            reason=str(exc)
    assert all(k=='LOOK' for k in a.tape.states)
    if a.s.latched or reason=='look_contact':
        raise RuntimeError((s,a.s.latched,reason))
    score=verdict(out,scene,'base') if out is not None else {}
    f=h.OUT/f"turn-{s}-{choice['action']}.npz"
    data.update({k:np.asarray(v) for k,v in a.tape.phys.items()})
    data.update(commands=np.asarray([z[3] for z in a.tape.segments]),restore_after=state(t))
    with f.with_suffix('.partial').open('xb') as fp:
        np.savez_compressed(fp,**data)
    f.with_suffix('.partial').rename(f)
    return dict(steps=a.tape.steps,reason=reason,ms=(perf_counter()-tic)*1000,sha=filehash(f),**score)


def worker(i):
    torch.set_num_threads(1)
    ledger.ROOT=Path('/kaggle/temp/look')
    rows=[]
    dev=[v for job,items in DATA['jobs'].items() if job.startswith('aff-data-') for v in items]
    with rig() as args:
        t,r,planner,model=args
        for rec in tqdm(dev[i::3],disable=i!=0,mininterval=5):
            scene=fixture(t,rec)
            packet,(_,before)=view.observe(t,r,rec['seed'],0)
            if before not in ('occluded','uncertain') or not aligned(packet):
                continue
            parent=sha256(state(t).tobytes()).hexdigest()
            for choice in previews(t,planner,packet):
                out=dict(steps=0,reason='not_executed',success=None,destination=None,wrong=None,ms=None,sha=None)
                if choice['reason']=='clear':
                    with patch.object(t,'d',copy.copy(t.d)):
                        out.update(trial(args,rec,scene,packet,choice,parent))
                rows.append(dict(seed=rec['seed'],parent=parent,split=rec['split'],before=before,action=choice['action'],
                    yaw=choice['yaw'],shoulder=choice['shoulder'],preview=choice['reason'],**out))
            h.write('progress'+str(i)+'.csv',rows)
    return [rows]


if __name__=='__main__':
    start=perf_counter()
    parallel(worker,('turns',))
    (h.OUT/'runtime.json').write_bytes(wire(dict(job=JOB,wall=perf_counter()-start,spec=filehash(Path('allocation.json')))))
