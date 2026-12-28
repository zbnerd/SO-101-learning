"""Held-object path learning, stage 1. Disjoint parent states; labelled by the original verifier."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import write,read,save

OUT = ROOT/'results/phase10-route-v1'
PRIVATE = ROOT/'results/local/phase109-route'
TAGS = ('left','right','above')
NOMINAL = np.array([[337.,115.],[175.,115.],[250.,180.]])
# Distinct geometry and parent starts for development scoring. Not the reserved independent cohort.
EVAL = [[None,(244,15,66),(194,82,67)],[(240,18,68),(310,105,222),(245,154,71)],
        [(249,14,64),(319,84,98),(218,55,75)],[(237,20,66),(255,124,71),(331,468,401)]]
RANGES = ((230,257,10,24,57,71),(181,217,56,97,56,85),(293,322,69,116,75,230),
          (230,268,102,161,58,81),(217,296,17,55,43,92),(232,253,9,21,54,72))


def schedule():
    for split,n,origin in [('train',16,6210000),('validation',2,6220000),('development',4,6230000)]:
        for j in range(n):
            parent = origin+100*j
            rng = np.random.default_rng(parent)
            boxes = [tuple(round(rng.uniform(lo,hi),3) for lo,hi in zip(r[::2],r[1::2])) for r in RANGES]
            if (split=='train' and j%4==0) or (split=='validation' and j==0):
                boxes.append(None)
            for k,wall in enumerate(EVAL[j] if split=='development' else boxes):
                yield dict(split=split,parent=parent,case=f'{split[0]}{j:02d}b{k}',seed=parent+k+1,
                           wall=None if wall is None else [x/1000 for x in wall])


@contextmanager
def setup(folder):
    z,_,_ = init(folder,ROOT/'.venv/so101-assets')
    import phase109_paths as paths
    with local_rig(z,False) as args:
        yield paths,args


@contextmanager
def station(paths,args,rows):
    mapping={x['case']:x['wall'] for x in rows}
    with patch.dict(paths.CASES,mapping,clear=True):
        model=paths.template(args[0].mj)
        a,res=paths.prefix(args,rows[0]['parent'])
        yield a,res,model


@contextmanager
def prepare(paths,state,scene):
    a,res,model=state
    case,seed=scene['case'],scene['seed']
    if not a.rec['qualified'] or not a.rec['hold']:
        yield None,'prefix'
        return
    t=paths.fork(a,model,case,seed)
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        packet,(b,why)=paths.bins.observe(t,r,seed,410)
        if (why!='clear' or not paths.bins.consistent(a.first,b) or paths.hidden_rays(packet,b)!=0
                or max(abs(t.d.qvel[t.va]))>.02):
            yield None,'sensor_'+why
            return
        pl=paths.MultiStart(a.p,paths.fb.Robot.read(t),res[-1],res[-2],b,paths.reading(case))
        goal=paths.ik(pl,[*pl.goal_xy,.115])
        if goal is None:
            yield None,'goal_ik'
            return
        yield (t,r,pl,goal),''


def inputs(pl,goal,wall):
    # Registered wall reading. Never use the actual jitter or simulator labels.
    return np.r_[pl.state.q,goal[:5],pl.bin.center,int(wall is not None),wall or [.245,0.,0.]]


def targets(seed):
    rng=np.random.default_rng(seed)
    for k in range(2):
        for j,point in enumerate(NOMINAL):
            x,z=point if k==0 else point+rng.uniform([-9,-6],[7,8])
            yield TAGS[j],k,[x/1000.,-.009,z/1000.]


def teachers(paths,state,scene):
    with prepare(paths,state,scene) as (context,why):
        for tag,k,xyz in targets(scene['seed']):
            row=dict(case=scene['case'],split=scene['split'],parent=scene['parent'],seed=scene['seed'],
                     target=tag,variant=k,x=xyz[0],z=xyz[2],valid=0,reason=why)
            if context:
                _,_,pl,goal=context
                mid=paths.ik(pl,xyz)
                info,_=paths.check(pl,tag,[mid,goal],goal,scene['case'])
                row.update({f'f{i}':x for i,x in enumerate(inputs(pl,goal,scene['wall']))})
                for key in ('valid','reason','kind','n600','residual_mm','servo_mm','seconds','length'):
                    row[key]=info.get(key)
                if mid is not None:
                    row.update({f'q{i}':x for i,x in enumerate(mid[:5])})
            yield row


def collect(worker,clear=False):
    OUT.mkdir(parents=True,exist_ok=True)
    rows=list(schedule())
    rows=[x for x in rows if (x['wall'] is None)==clear]
    key='clear' if clear else 'bank'
    with setup(PRIVATE/f'{key}{worker}') as (paths,args):
        parents=sorted({x['parent'] for x in rows if x['split']!='development'})
        for p in parents[worker::4]:
            scenes=[x for x in rows if x['parent']==p]
            with station(paths,args,scenes) as state:
                data=[v for x in scenes for v in teachers(paths,state,x)]
            write(PRIVATE/f'{key}{p}.csv',data)
            print(p,len(data),sum(v['valid'] for v in data),flush=True)


def combine():
    rows=list(schedule())
    sources={(x['parent'],'clear' if x['wall'] is None else 'bank') for x in rows if x['split']!='development'}
    data=[v for p,k in sorted(sources) for v in read(PRIVATE/f'{k}{p}.csv')]
    assert len(data)==678
    write(OUT/'teachers.csv',data)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'scenes.json',list(schedule()))
    elif sys.argv[1]=='combine':
        combine()
    else:
        collect(int(sys.argv[1]),'clear' in sys.argv)
