"""Default Phase 10.9 MuJoCo generation and execution. No hardware paths."""
from pathlib import Path
import json
from unittest.mock import patch

# 6211 is now diagnostic. Reserve both the initial pool and its spare draws.
FINAL = range(6291000,6293000)
NOMINAL_MM = 122
TRACKING_MM = 3


def request(start,count):
    """Partition each thousand-seed diagnostic block into a main and a spare stream."""
    if not (isinstance(start,int) and start%1000==0 and start>=6241000 and 1<=count<=200):
        raise ValueError('expected a new thousand-seed block and 1..200 slots')
    if start in FINAL:
        raise ValueError('reserved for final evaluation')
    return dict(start=start,count=count)


def check_seed(seed):
    if not isinstance(seed,int) or seed%2 or seed<0 or seed in FINAL:
        raise ValueError('not an available diagnostic round-bin seed')


def initial(t,seed):
    """Use active contact pairs at t=0. Table support and internal contacts are not overlap."""
    check_seed(seed)
    from phase09_gates_probe import cam,old,fingerprint
    from phase09_compare import stamp
    from phase09_multi_reach import robot_ids
    with patch.dict(old.START,both=seed):
        scene=old.layout('both',seed)
    if scene.shape!='round_bin' or t.mj.__version__!='3.3.7':
        raise RuntimeError('unexpected fixture')
    t.configure(seed,False)
    t.place(scene.props(cam.scene.prop))
    m,d=t.m,t.d
    before=stamp(t,scene.shape)
    if d.time!=0 or abs(d.qpos[t.qa[0]])>1e-12:
        raise RuntimeError('expected HOME before the first command')
    t.mj.mj_forward(m,d)
    links=set(robot_ids(m))
    block=set(t.geoms['block'])
    wall=set(t.geoms['round_bin'])
    if not links or not block or not wall:
        raise RuntimeError('missing collision geometries')
    pairs=dict(robot_bin=(links,wall),robot_block=(links,block),block_bin=(block,wall))
    hits={key:[] for key in pairs}
    for c in d.contact:
        a,b=int(c.geom1),int(c.geom2)
        for key,(left,right) in pairs.items():
            if (a in left and b in right) or (a in right and b in left):
                hits[key].append(float(c.dist)*1000)
    if d.time!=0 or stamp(t,scene.shape)!=before:
        raise RuntimeError('placement check changed state')
    contacts=sum(map(len,hits.values()))
    return dict(seed=seed,scene=fingerprint(scene),initial=before,draws=scene.attempts,
                **{key:len(v) for key,v in hits.items()},contacts=contacts,
                min_mm=min((mm for v in hits.values() for mm in v),default=''),
                accepted=int(not contacts),commands=0)


def generate(t,seeds,spares,*,limit=100,probe=initial):
    """Consume spare seeds in order. Preserve every rejection and never replace a task failure."""
    seeds=list(seeds)
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('empty or duplicate slots')
    for seed in seeds:
        check_seed(seed)
    used=set(seeds)
    reserve=iter(spares)
    scenes=set()
    log=[]
    items=[]
    for slot,seed in enumerate(seeds):
        current=seed
        for attempt in range(1,limit+1):
            row=probe(t,current)
            if row['scene'] in scenes:
                raise ValueError('repeated scene fingerprint')
            scenes.add(row['scene'])
            if row['commands'] or bool(row['accepted'])!=bool(row['contacts']==0):
                raise RuntimeError('invalid contact audit')
            log.append(dict(slot=slot,requested=seed,attempt=attempt,**row))
            if row['accepted']:
                items.append(dict(seed=current,scene=row['scene'],group='both',split='diagnostic'))
                break
            if attempt==limit:
                raise RuntimeError('initial contact resampling limit reached')
            current=next(reserve,None)
            if current is None:
                raise RuntimeError('spare stream exhausted')
            check_seed(current)
            if current in used:
                raise ValueError('reused seed')
            used.add(current)
    return items,log


def batch(t,start,count):
    request(start,count)
    return generate(t,range(start,start+2*count,2),range(start+400,start+1000,2))


def worker(jobs):
    # Keep the measured shoulder scope and sensor-side uncertainty floor exactly as evaluated.
    from phase109_gaprun import worker as execute
    return execute((jobs,dict(policy='candidate',extra_mm=TRACKING_MM)))


def run():
    from phase109_gaprun import post
    from phase109_evidence import table,save,mounts
    post.torch.set_num_threads(1)
    mounts()
    cfg=json.loads(Path('request.json').read_bytes())
    with post.old.rig() as (t,_,_,_):
        items,log=batch(t,**cfg)
    table('draws.csv',log)
    save('fixtures.json',dict(request=cfg,nominal_mm=NOMINAL_MM,extra_mm=TRACKING_MM,items=items))
    # Carry the checked state hash to the existing paired worker for independent replay verification.
    accepted={x['seed']:x for x in log if x['accepted']}
    jobs=[(x,dict(track=f"both_{x['seed']}_pilot",scene=x['scene'],initial=accepted[x['seed']]['initial']),
           post.SPEC['paired'][0]) for x in items]
    h=post.old.ledger.filehash
    save('setup.json',dict(fixtures=h(Path('request.json')),mujoco='3.3.7',hz=30,substeps=20,deadline=30,
         python=post.platform.python_version(),torch=str(post.torch.__version__),
         numpy=post.np.__version__,scipy=post.scipy.__version__,
         source={f.name:h(f) for f in Path.cwd().glob('phase*.py')}))
    results=worker(jobs)
    for key in results[0]:
        table(key+'.csv',[r for e in results for r in e[key]])


if __name__=='__main__':
    run()
