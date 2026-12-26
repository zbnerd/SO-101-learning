"""Isolated 10.9 LOOK counterfactuals. No controller or detector substitutes."""
import os, sys, json, csv, shutil, copy, random
from pathlib import Path
from hashlib import sha256
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT/'results/phase10-spatial-v1'
OUT=ROOT/'results/phase10-multipath-v1'
RUN='look109-v1'
ACTIONS=['minus_turn','plus_turn','adapt_turn','shoulder']+['sample'+str(i) for i in range(4)]
def digest(f):
    return sha256(f.read_bytes()).hexdigest()

def identity(spec):
    return sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()

def permitted(split,mode,row,status,aligned,veto):
    return (split in ('train','validation') and mode=='original' and row['eligible']==1
            and row['gate']=='clear' and row['supervisor']=='dry_pass' and aligned and status not in veto)

def init(work,assets,detector=None):
    os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',LP_NUM_THREADS='1',EGL_PLATFORM='surfaceless')
    work.mkdir(exist_ok=True,parents=True)
    os.chdir(work)
    meta=ROOT/'results/phase09-scene-check-v1/scene_check.json'
    import phase09_hover as h, phase09_catalog as cat, mujoco as mj
    assert mj.__version__=='3.3.7' and digest(meta)==h.replay.SCENE
    files=json.loads(meta.read_bytes())['files']
    for f,expected in files.items():
        if f.endswith(('.xml','.stl')):
            assert digest(assets/f)==expected,f
    inp=work/'input'
    inp.mkdir(exist_ok=True)
    shutil.copyfile(meta,inp/meta.name)
    if not (inp/'sim_assets').exists():
        (inp/'sim_assets').symlink_to(assets)
    assert (inp/'sim_assets').resolve()==assets.resolve()
    h.INPUT=inp
    # Only the MJ handle is consumed by detection_scenes.setup. No unit conversion here.
    h.replay.scene=lambda table:(mj,)
    cat.Path=lambda path: work/'base_scene.xml' if str(path).endswith('/base_scene.xml') else Path(path)
    shutil.copyfile(ROOT/'results/phase09-pair-v1/protocol.json','protocol.json')
    config=json.loads((PREV/'zo-bank/runtime.json').read_bytes())['config']
    source={f.name:digest(f) for f in (ROOT/'research').glob('phase09*.py')}
    source.update({f.name:digest(f) for f in (ROOT/'research').glob('phase10_zone*.py')})
    spec=dict(run=RUN,mode='all_original',version=1,actions=ACTIONS,seed=709,
              allocation=digest(PREV/'zo-bank.json'),collector=digest(Path(__file__).resolve()),
              source=identity(source),depth=digest(detector) if detector else None)
    alloc=json.loads((PREV/'zo-bank.json').read_bytes())
    alloc['collection']=spec
    Path('allocation.json').write_text(json.dumps(alloc,sort_keys=True))
    config.update(commit=alloc['base'],source=source|{'allocation.json':digest(Path('allocation.json'))})
    Path('records.json').write_text(json.dumps(config))
    sys.argv=[sys.argv[0],RUN]
    import phase10_zone_roll as z, phase09_scene_view as policy
    z.ledger.ROOT=work/'episodes'
    z.h.OUT=work
    if detector:
        assert digest(detector)==policy.DEPTH_SHA
        for name in ['locations.csv','regions.json']:
            shutil.copyfile(ROOT/'results/phase09-multi-v1'/name,inp/name)
        shutil.copyfile(detector,inp/'depth.joblib')
    return z,alloc,identity(alloc)

@contextmanager
def local_rig(z,depth):
    import phase09_scene_view as policy
    import phase10_aff_turn as turn
    from phase10_aff_views import cam
    original=turn.inspect
    def inspect(t,r,model,s,packets,option,initial):
        if model is None and initial=='clear' and z.aligned(packets['top'][0]):
            raise z.Stop('missing_depth_model')
        return original(t,r,model,s,packets,option,initial)
    with patch.object(policy,'load',policy.load if depth else lambda:None),patch.object(turn,'inspect',inspect):
        with z.rig() as args:
            yield args

def run(z,args,rec,order,work,spec):
    seed=rec['seed']
    t,r,p,model=args
    scene=z.fixture(t,rec)
    parent=lambda:sha256(z.state(t).tobytes()).hexdigest()
    before=parent()
    packet,(_,why)=z.view.observe(t,r,seed,0)
    assert parent()==before
    robot=z.motion.fb.Robot.read(t)
    plan=list(z.paths(robot,packet,seed,True))
    assert [a for a,_ in plan]==ACTIONS
    if order=='reverse': plan.reverse()
    if order=='shuffle': random.Random(803+seed).shuffle(plan)
    rows=[]
    for name,u in plan:
        assert parent()==before
        x=dict(seed=seed,split=rec['split'],group=rec['group'],mode='original',action=name,
               q_end=json.dumps(u[-1].tolist()),before=why,parent=before,issued=0,success=None,
               steps=0,gate='unknown_height',eligible=0,supervisor='not_reached',reason='blocked',
               aligned=int(z.aligned(packet)),veto=int(why in z.VETO),order=order,spec=spec)
        try:
            env=z.motion.envelope(packet)
            z._evaluate(p,z.motion,robot,u,packet,env,x)
        except z.Stop as err:
            x['gate']=str(err)
        if permitted(rec['split'],'original',x,why,z.aligned(packet),z.VETO):
            x.update(z.branch(args,rec,scene,packet,u,name,before))
            x['issued']=int(x['steps']>0)
            path=work/f'turn-{seed}-{name}.npz'
            with np.load(path,allow_pickle=False) as f:
                q=f['q']
                if len(q)==20*len(u):
                    ticks=np.ceil(len(q)*np.array([.25,.5,.75])).astype(int)-1
                    x.update(knots=json.dumps(q[ticks,:5].tolist()),arrived=int(x['reason'] not in ('look_contact','look_unstable')),
                             qsha=sha256(q.tobytes()).hexdigest())
        elif x['eligible']:
            x['reason']='veto' if x['veto'] else 'misaligned' if not x['aligned'] else 'diagnostic'
        x['after_parent']=parent()
        assert x['after_parent']==before
        rows.append(x)
    return rows

def verify(record,spec):
    if record.get('spec')!=spec or len(record['rows'])!=8:
        raise ValueError("checkpoint identity")
    rows=record['rows']
    assert set(x['action'] for x in rows)==set(ACTIONS)
    for x in rows:
        assert x['parent']==x['after_parent'] and x['spec']==spec
        if x['issued']:
            assert x['eligible'] and x['gate']=='clear' and x['supervisor']=='dry_pass'
            assert not x['veto'] and x['aligned'] and x['steps']>0
        else:
            assert not x['steps'] and x['success'] is None
    return rows

def signature(rows):
    return {x['action']:tuple(x.get(k) for k in ('gate','eligible','supervisor','issued','steps',
            'success','reason','parent','after_parent','qsha','q_end','before')) for x in rows}

def worker(job):
    i,base,assets,detector,pilot,n=job
    work=base/('pilot' if pilot else 'full')/str(i)
    z,alloc,spec=init(work,assets,detector)
    code=base/('pilot' if pilot else 'full')
    records=[r for r in alloc['jobs']['zo-bank'] if r['split'] in ('train','validation')]
    assert len(records)==600 and len({r['seed'] for r in records})==600
    if pilot:
        records=records[:3]
    else:
        assert (base/'pilot/ok').read_text()==spec
    z.ledger.ROOT=work/'episodes'
    with local_rig(z,detector) as args:
        for rec in records[i::n]:
            s=rec['seed']
            history=[]
            for order in (['forward','reverse','shuffle'] if pilot else ['forward']):
                dest=code/f'{s}-{order}.json'
                if dest.exists():
                    data=json.loads(dest.read_bytes())
                    verify(data,spec)
                    for x in data['rows']:
                        if x.get('sha'):
                            assert digest(base/data['dir']/f"turn-{s}-{x['action']}.npz")==x['sha']
                else:
                    trial=work/order
                    trial.mkdir(exist_ok=True)
                    z.ledger.ROOT=trial/'episodes'
                    z.h.OUT=trial
                    import tempfile
                    with tempfile.TemporaryDirectory(dir=trial) as tmp:
                        z.ledger.ROOT=Path(tmp)
                        rows=run(z,args,rec,order,trial,spec)
                    data={'spec':spec,'dir':str(trial.relative_to(base)),'rows':rows}
                    verify(data,spec)
                    dest.with_suffix('.partial').write_bytes(z.wire(data))
                    dest.with_suffix('.partial').rename(dest)
                history.append(signature(data['rows']))
            assert all(x==history[0] for x in history)
            print('pilot' if pilot else 'full',s,flush=True)
    return spec

if __name__=='__main__':
    import argparse, multiprocessing as mp
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--assets',type=Path,default=ROOT/'.venv/so101-assets')
    parser.add_argument('--detector',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    opts=parser.parse_args()
    base=opts.out.resolve()
    for pilot in (True,False):
        n=min(3,opts.workers) if pilot else opts.workers
        with mp.get_context('spawn').Pool(n) as pool:
            specs=pool.map(worker,[(i,base,opts.assets.resolve(),opts.detector.resolve() if opts.detector else None,pilot,n) for i in range(n)])
        assert len(set(specs))==1
        (base/('pilot' if pilot else 'full')/'ok').write_text(specs[0])
