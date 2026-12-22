"""Phase 10.4. Immutable parent and stationary alternatives followed by a separate G clone."""
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import copy
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tqdm.auto import tqdm
from phase09_pitch_roll import JOB, DATA, ledger, rig, parallel, h, layout, negative
from phase09_pitch_ycontrol import Observer
from phase09_compare import Audit
from phase09_expert import wire, filehash
from phase09_payload_protocol import fingerprint
from phase10_aff_views import ACTIONS, OFFSETS, describe, inspect, previews, view, cam, Stop


def fixture(t, rec):
    seed,case=rec['seed'],rec['case']
    scene=layout(dict(rec,scene=rec['original']))
    if case=='self_hide':
        scene=replace(scene,dest=(.211,-.048,0.))
    if case=='edge':
        scene=replace(scene,cube=(.275,.012,0.))
    assert fingerprint(scene)==rec['scene']
    negative.make_scene(t,scene,seed,case)
    if case in ('carry','absent'):
        parts=scene.props(cam.scene.prop)
        if case=='carry':
            parts.append(cam.scene.prop('can',[.202,0.],3))
        else:
            parts.pop(1)
        t.configure(seed,False)
        t.place(parts)
    return scene


def verdict(result, scene, case):
    # Post-hoc only. An observed pose is not an authorization to move.
    b=result['bin_xy']
    found=bool(b is not None and case!='absent' and result['bin_class']==scene.shape and
               np.linalg.norm(b-scene.dest[:2])<=.01)
    target=result['target']
    success=bool(found and target is not None and np.linalg.norm(target[:2]-scene.cube[:2])<=.01)
    return dict(destination=int(found),success=int(success),wrong=int(target is not None and not success))


def state(t):
    spec=t.mj.mjtState.mjSTATE_INTEGRATION
    x=np.empty(t.mj.mj_stateSize(t.m,spec))
    t.mj.mj_getState(t.m,t.d,x,spec)
    return x


def baseline(args, rec, scene, store):
    t=args[0]
    s=rec['seed']
    a=Observer(*args,s)
    a.configure('G')
    a.preview_only=False
    a.rec['shape']=scene.shape
    db=ledger.episode(JOB,s,rec['scene'],'diagnostic','G')
    a.tape=ledger.Capture(t,a,db)
    a.tape.audit=Audit(t,scene.shape)
    original=a.go
    obs={}
    def stop_at_pose(stage):
        original(stage)
        if stage=='ESTIMATE_POSE':
            raise Stop('ok')
    def capture(fn):
        def record(*args,**kwargs):
            out=fn(*args,**kwargs)
            if out[0] is not None:
                obs['pos']=out[0].item.position.copy()
            return out
        return record
    start=perf_counter()
    api=t.mj
    with ExitStack() as stack:
        stack.enter_context(patch.object(t,'mj',a.tape))
        stack.enter_context(patch.object(a,'go',stop_at_pose))
        stack.enter_context(patch.object(cam.servo,'initial',capture(cam.servo.initial)))
        stack.enter_context(patch.object(a,'review',capture(a.review)))
        stack.enter_context(a.tape.observe())
        a.hooks(stack)
        try:
            a.prepare()
            raise AssertionError('crossed the observation boundary')
        except Stop as e:
            reason=str(e)
    assert t.mj is api and all(x=='LOOK' for x in a.tape.states)
    b=getattr(a,'first',None)
    target=obs['pos'] if reason=='ok' else None
    result=dict(target=target,bin_xy=b.center if b else None,bin_class=b.name if b else None)
    for field,x in a.tape.phys.items():
        store['G_'+field]=np.asarray(x)
    store['G_requests']=wire([a.decisions,a.looks,a.views,result])
    return dict(reason=reason,steps=a.tape.steps,views=len(a.views),turns=sum(x['arrived'] for x in a.looks),
                attempts=len(a.looks),latched=a.s.latched or '',ms=1000*(perf_counter()-start),
                **verdict(result,scene,rec['case']))


def scene_rows(args, rec):
    t,r,p,model=args
    s,case=rec['seed'],rec['case']
    tic=perf_counter()
    scene=fixture(t,rec)
    world=copy.copy(t.d)
    x0=state(t)
    parent=sha256(x0.tobytes()).hexdigest()
    common=dict(seed=s,scene=rec['scene'],parent=parent,split=rec['split'],group=rec['group'],
                shape=scene.shape,case=case)
    arrays={'restore':x0}
    packets={}
    home=Observer(*args,s).robot()
    arrays['robot']=np.concatenate(home)
    # Keep the observation noise generator unchanged and archive exact calibrated arrays.
    previous=SimpleNamespace(snapshot=t.snapshot)
    def noise(r,seed,i,*a,**kw):
        return negative.data_for(previous,r,seed,i,case)
    with ExitStack() as stack:
        if case in ('partial','missing','noise','extrinsic'):
            stack.enter_context(patch.object(t,'snapshot',noise))
        if case=='appearance':
            before=t.m.light_diffuse.copy(),t.m.mat_rgba.copy()
            stack.callback(np.copyto,t.m.light_diffuse,before[0])
            stack.callback(np.copyto,t.m.mat_rgba,before[1])
            t.m.light_diffuse[:]*=.64
            t.m.mat_rgba[:,:3]*=[.8,.7,.9]
        initial,(b0,status)=view.observe(t,r,s,0)
        features=describe(home,initial,status)
        for name,dy in [('initial',0.),*OFFSETS.items(),('wrist_support',0.)]:
            with view.shift(t,dy):
                time=perf_counter()
                camera='wrist_cam' if name=='wrist_support' else 'top'
                if name=='initial':
                    pkt,info=initial,(b0,status)
                elif camera=='top':
                    pkt,info=view.observe(t,r,s,1)
                else:
                    pkt,info=view.wrist(t,r,s,1),(None,'support_view')
                cloud,n=view.points(pkt)
                packets[name]=(pkt,info,cloud,n,1000*(perf_counter()-time))
                r.update_scene(t.d,camera=camera,scene_option=t.opts)
                if name!='initial':
                    arrays[name+'_rgb']=r.render().copy()
                z,c=pkt[0]['top']
                arrays[name+'_depth']=z
                if name!='initial':
                    arrays[name+'_reference']=pkt[1]['top']
                    arrays[name+'_calibration']=np.r_[c.origin,c.rotation.ravel(),c.fovy]
                if name=='top':
                    arrays['front_depth'],front=pkt[0]['front']
                    arrays['front_reference']=pkt[1]['front']
                    arrays['front_calibration']=np.r_[front.origin,front.rotation.ravel(),front.fovy]
                    r.update_scene(t.d,camera='front',scene_option=t.opts)
                    arrays['front_rgb']=r.render().copy()
        assert t.d.time==0
        options=[]
        for action in ACTIONS:
            with patch.object(t,'d',copy.copy(world)):
                assert np.array_equal(x0,state(t))
                out=inspect(t,r,model,s,packets,action,status)
                assert t.d.time==0
            options.append((action,out))
        angles=[dict(common,**u) for u in previews(t,p,initial)]
    rows=[]
    for name,out in options:
        chosen=out['selected'] or 'top'
        data=packets[chosen]
        after=describe(home,data[0],data[1][1])
        report=verdict(out,scene,case)
        row=dict(common,episode=f'{JOB}-{s}',action=name,before=status,sim=0,steps=0,issued=0,
                 stage='OBSERVE',observation_run=1,physical_success=None,
                 observation_terminal=1,truncated=0,features=wire(features).decode(),
                 after=wire(after).decode(),state_id=parent+'-'+name,**out,**report)
        rows.append(row)
    assert np.array_equal(world.qpos,t.d.qpos)
    base=[]
    if case=='base':
        with patch.object(t,'d',copy.copy(world)):
            assert np.array_equal(state(t),x0)
            base=[dict(common,**baseline(args,rec,scene,arrays))]
    arrays['events']=wire(dict(initial='top',alias={'initial_rgb':'top_rgb','initial_reference':'top_reference',
        'initial_calibration':'top_calibration'},rows=rows,arm=angles,baseline=base))
    arrays['teacher']=wire(dict(cube=scene.cube,dest=scene.dest,shape=scene.shape,case=case))
    return rows,angles,base,arrays,tic


def checkpoint(args,rec):
    dest=h.OUT/'branches'/str(rec['seed'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        bill=json.loads((dest/'receipt.json').read_bytes())
        assert bill['sha']==filehash(dest/'record.npz') and bill['spec']==filehash(Path('allocation.json'))
        with np.load(dest/'record.npz',allow_pickle=False) as z:
            data=json.loads(z['events'].item())
        return data['rows'],data['arm'],data['baseline'],bill
    rows,angles,base,arrays,tic=scene_rows(args,rec)
    stage=dest.with_suffix('.pending')
    stage.mkdir(exist_ok=True)
    blob=stage/'record.npz'
    np.savez_compressed(blob,**arrays)
    with np.load(blob,allow_pickle=False) as z:
        assert len(json.loads(z['events'].item())['rows'])==len(ACTIONS)
        assert set(z.files)==set(arrays)
    bill=dict(seed=rec['seed'],spec=filehash(Path('allocation.json')),sha=filehash(blob),
              size=blob.stat().st_size,seconds=perf_counter()-tic,n=len(rows),previews=len(angles))
    (stage/'receipt.json').write_bytes(wire(bill))
    stage.rename(dest)
    return rows,angles,base,bill


def worker(i):
    torch.set_num_threads(1)
    ledger.ROOT=Path('/kaggle/temp/aff')
    tables=[[],[],[],[]]
    start=perf_counter()
    with rig() as args:
        if not i:
            (h.OUT/'runtime.json').write_bytes(wire(dict(job=JOB,policy=ledger.policy.DEPTH_SHA,
                mujoco=args[0].mj.__version__,dt=args[0].m.opt.timestep,python=sys.version,
                numpy=np.__version__,spec=filehash(Path('allocation.json')),candidates=ACTIONS)))
        for rec in tqdm(DATA['jobs'][JOB][i::3],disable=i!=0,desc='장면 수집 · worker 0',mininterval=5):
            rows,angles,base,bill=checkpoint(args,rec)
            for dst,batch in zip(tables,[rows,angles,base,[bill]]):
                dst.extend(batch)
            h.write('progress'+str(i)+'.csv',tables[-1])
    print('DONE',i,len(tables[-1]),perf_counter()-start,flush=True)
    return tables


if __name__=='__main__':
    tic=perf_counter()
    parallel(worker,('actions','previews','baseline','receipts'))
    path=h.OUT/'runtime.json'
    path.write_bytes(wire(dict(json.loads(path.read_bytes()),wall=perf_counter()-tic)))
