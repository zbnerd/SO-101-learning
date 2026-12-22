"""10.7/8. Isolated sensor branches, unchanged 600 Hz LOOK gate and post-hoc distances."""
import copy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from tqdm import tqdm
from phase10_aff_capture import (DATA, JOB, Observer, ledger, h, fixture, state, rig, wire, Stop,
                                 parallel, filehash)
from phase10_aff_views import view, motion, describe, aligned, VETO
from phase10_aff_turn import trial
from phase09_pitch_yblind import _evaluate, _bin_bound
from phase09_pitch_yclear import verify
import phase10_zone_map as spatial


def collect(args,seed):
    t,r,p,_=args
    x0=state(t)
    arrays={'restore':x0}
    clouds=[]
    readings=[]
    packets=[]
    for j,(dy,frame) in enumerate(((0.,0),(-.17,1),(.17,2),(0.,3))):
        with patch.object(t,'d',copy.copy(t.d)),view.shift(t,dy):
            packet,(_,why)=view.observe(t,r,seed,frame)
            packets.append((packet,why,dy))
            cloud,n=view.points(packet)
            clouds.append(cloud)
            readings.append(spatial.rays(packet))
            z,c=packet[0]['top']
            r.update_scene(t.d,camera='top',scene_option=t.opts)
            arrays[f'depth{j}']=z
            arrays[f'cloud{j}']=cloud
            if j!=3:
                arrays[f'rgb{j}']=r.render().copy()
                arrays[f'ref{j}']=packet[1]['top']
                arrays[f'cal{j}']=np.r_[c.origin,c.rotation.ravel(),c.fovy]
    packet,why,_=packets[0]
    a=Observer(*args,seed)
    arrays['robot']=np.concatenate(a.robot())
    arrays['features']=describe(a.robot(),packet,why)
    tic=perf_counter()
    maps=spatial.grids(readings)
    elapsed=1000*(perf_counter()-tic)
    arrays.update(maps)
    bounds={}
    try:
        bounds['original']=motion.envelope(packet)
        if all(aligned(pkt,dy) and code not in VETO for pkt,code,dy in packets):
            supports=[motion.envelope(pkt)[1] for pkt,code,dy in packets]
            bounds['fusion']=(bounds['original'][0],np.min(supports,0))
            bounds['interval']=spatial.support(clouds)
    except (ValueError,Stop):
        pass
    assert np.array_equal(state(t),x0)
    return arrays,packet,why,bounds,elapsed


def commands(robot,yaw,delta):
    """Synchronised quintic, last seven commands hold the endpoint."""
    delta=np.asarray(delta)
    amp=max(abs(yaw-robot.ctrl[0]),max(abs(delta)))
    n=len(motion.yaw_path(robot,robot.ctrl[0]+amp))-7
    return robot.ctrl+np.r_[motion.arm.ramp(n),np.ones(7)][:,None]*np.r_[yaw-robot.ctrl[0],delta,0.]


def paths(robot,packet,seed,extended):
    for name,yaw,ds in [('minus_turn',-1.4,0.),('plus_turn',1.4,0.),
                         ('adapt_turn',view.choose(packet,(-1.4,1.4))/2,0.),('shoulder',0.,-.18)]:
        u=motion.yaw_path(robot,yaw)
        if ds:
            u[:-7,1]+=motion.arm.ramp(len(u)-7)*ds
            u[-7:,1]+=ds
        yield name,u
    if extended:
        rng=np.random.default_rng([seed,709])
        for j in range(4):
            y=(-1)**j*rng.uniform(.25,1.4)
            yield f'sample{j}',commands(robot,y,rng.uniform([-.24,-.08,-.15,-.2],[.05,.26,.15,.2]))


def teacher_grid(t,shape):
    solid=np.zeros(len(spatial.GRID),bool)
    for key in ('block',shape):
        for g in t.geoms[key]:
            if not (t.m.geom_contype[g] or t.m.geom_conaffinity[g]):
                continue
            x=(spatial.GRID-t.d.geom_xpos[g])@t.d.geom_xmat[g].reshape(3,3)
            dims=t.m.geom_size[g]
            if t.m.geom_type[g]==t.mj.mjtGeom.mjGEOM_BOX:
                solid|=(abs(x)<=dims).all(1)
            else:
                assert t.m.geom_type[g]==t.mj.mjtGeom.mjGEOM_CYLINDER
                solid|=(np.linalg.norm(x[:,:2],axis=1)<=dims[0])&(abs(x[:,2])<=dims[1])
    return solid.reshape(spatial.SHAPE)


def grade(t,scene,arrays,bounds,rows,poses):
    # Run only after all predictions and actions are fixed. Never passed to policy.
    truth=teacher_grid(t,scene.shape)
    stats=[dict(method=k,**spatial.score(arrays[k],truth))
           for k in ('voxel','probabilistic','surface','history')]
    errors={}
    for key,(axes,bound) in bounds.items():
        delta=(bound-_bin_bound(t,scene.shape,axes))*1000
        errors[key]=dict(excess_mm=delta.mean(),least_mm=delta.min(),worst_mm=delta.max())
        arrays[key+'_support']=bound
    cache={}
    for item,q in zip(rows,poses):
        item.update(errors.get(item['mode'],{}))
        if q is None:
            continue
        key=q.tobytes()
        if key not in cache:
            record=verify(t,scene.shape,q)
            record['obstacle']='block' if record['other'] in t.geoms['block'] else scene.shape
            cache[key]=record
        item.update({'oracle_'+k:v for k,v in cache[key].items()})
    return stats,truth


def branch(args,rec,scene,packet,u,name,parent):
    # trial rechecks the original envelope, rates, 600 Hz servo, contact and live supervisor.
    t=args[0]
    label=dict(action=name,yaw=float(u[-1,0]),shoulder=0.)
    with patch.object(t,'d',copy.copy(t.d)),patch.object(motion,'yaw_path',lambda *_:u.copy()):
        return trial(args,dict(rec,split='diagnostic' if rec['split']=='pilot' else rec['split']),
                     scene,packet,label,parent)


def evaluate(args,rec,extension=None):
    tic=perf_counter()
    t,r,p,model=args
    seed=rec['seed']
    scene=fixture(t,rec)
    arrays,packet,why,bounds,ms=collect(args,seed)
    parent=sha256(arrays['restore'].tobytes()).hexdigest()
    robot=motion.fb.Robot.read(t)
    dev=rec['split'] in ('pilot','train','validation')
    rows,poses=[],[]
    moved=0
    for name,u in paths(robot,packet,seed,dev):
        arrays['plan_'+name]=u
        for mode,bound in (bounds or {'original':None}).items():
            result=dict(action=name,mode=mode,seconds=len(u)/30,q_end=wire(u[-1]).decode(),
                        steps=0,success=None,reason='not_executed',issued=0)
            if bound is None:
                result.update(gate='unknown_height',eligible=0)
                point=None
            else:
                with patch.object(motion,'envelope',lambda _:bound):
                    point=_evaluate(p,motion,robot,u,packet,bound,result)
            if (dev and mode=='original' and result['eligible'] and moved<2 and why not in VETO
                    and aligned(packet) and (name.startswith('sample') or moved==0)):
                result.update(branch(args,rec,scene,packet,u,name,parent))
                result['issued']=int(result['steps']>0)
                moved+=result['issued']
            rows.append(result)
            poses.append(None if point is None else point[0])
    extra=[]
    if extension:
        extra=extension(args,seed,why,arrays)
    assert np.array_equal(arrays['restore'],state(t))
    stats,teacher=grade(t,scene,arrays,bounds,rows,poses)
    common=dict(seed=seed,split=rec['split'],group=rec['group'],before=why)
    out=h.OUT/'zone'/str(seed)
    stage=out.with_suffix('.partial')
    stage.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(stage/'sensor.npz',**arrays)
    np.savez_compressed(stage/'teacher.npz',occupied=teacher,bin_pose=scene.dest,cube_pose=scene.cube)
    for file in stage.glob('*.npz'):
        with np.load(file,allow_pickle=False) as stored:
            for key in stored:
                assert stored[key].dtype!=object
    bill=dict(**common,parent=parent,scene=rec['scene'],issued=moved,features=wire(arrays['features']).decode(),
              map_ms=ms,memory=sum(a.nbytes for a in arrays.values()),
              sensor=filehash(stage/'sensor.npz'),teacher=filehash(stage/'teacher.npz'),
              size=sum(f.stat().st_size for f in stage.glob('*.npz')),wall=perf_counter()-tic)
    record=([bill],[dict(common,**b) for b in rows],[dict(common,**b) for b in stats])
    if extension:
        from phase10_aff_capture import verdict
        record+=([dict(common,**r,**verdict(r,scene,rec['case'])) for r in extra],)
    (stage/'checkpoint.json').write_bytes(wire(dict(data=record,spec=filehash(Path('allocation.json')))))
    stage.rename(out)
    return record


RECOVERY = None


def worker(index,extension=None):
    global RECOVERY
    roots=[p.parent for p in Path('/kaggle/input').rglob('zone') if p.is_dir() and
           (p.parent/'runtime.json').exists() and
           json.loads((p.parent/'runtime.json').read_bytes()).get('spec')==filehash(Path('allocation.json'))]
    if roots:
        RECOVERY,=roots
    torch.set_num_threads(1)
    ledger.ROOT=Path('/kaggle/temp/zone')
    tables=[[],[],[]]+([[]] if extension else [])
    with rig() as args:
        for rec in tqdm(DATA['jobs'][JOB][index::3],disable=index!=0,mininterval=5):
            root=h.OUT/'zone'/str(rec['seed'])
            # Optional recovery from one exact saved private block.
            if not root.exists() and RECOVERY:
                prior=RECOVERY/'zone'/root.name
                if (prior/'checkpoint.json').exists():
                    root=prior
            if root.exists():
                receipt=json.loads((root/'checkpoint.json').read_bytes())
                assert receipt['spec']==filehash(Path('allocation.json'))
                record=receipt['data']
                for key in ('sensor','teacher'):
                    assert filehash(root/(key+'.npz'))==record[0][0][key]
            else:
                record=evaluate(args,rec,extension)
            for rows,part in zip(tables,record):
                rows.extend(part)
            h.write(f'progress{index}.csv',tables[0])
    return tables


if __name__=='__main__':
    start=perf_counter()
    parallel(worker,('scenes','choices','maps'))
    (h.OUT/'runtime.json').write_bytes(wire(dict(job=JOB,wall=perf_counter()-start,
        config=ledger.CONFIG,spec=filehash(Path('allocation.json')),hz=[600,30],minimum_mm=8)))
