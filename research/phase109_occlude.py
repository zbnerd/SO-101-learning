"""Private, read-only post-run scoring. No paths, controller actions or simulation steps."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import multiprocessing as mp

import numpy as np
import phase109_evidence as evidence
from phase09_compare import stamp
from phase09_gates_probe import layout,cam,rig
from phase09_carry_bin import Bin
from phase09_expert_pack import unpack
from phase109_soloobstacle import OFFSETS,probe
import phase109_floor as bank


def restore_prior(x):
    def pair(a,b):
        return np.array([x[a],x[b]],float)
    return Bin(x['name'],pair('center_x','center_y'),pair('ox','oy'),pair('ix','iy'),
               *[float(x[k]) for k in ('yaw','height','floor','confidence','uncertainty')],
               x['status'],float(x['coverage']),int(x['count']))


def target_cells(d):
    # Additional diagnostic stratum, chosen before any occupied render. Do not
    # duplicate standard locations or select on a missed/accepted obstacle.
    locations = np.rint(1000*bank.GRID).astype(int)
    order = np.argsort(-d,kind='stable')
    return [tuple(locations[i]) for i in order if tuple(locations[i]) not in OFFSETS][:9]


def replay(t,r,job):
    from phase09_sight import crop
    row,receipt,trace,root = job
    seed = int(row['seed'])
    scene = layout(row)
    t.configure(seed,False)
    t.place(scene.props(cam.scene.prop))
    assert stamp(t,scene.shape)==row['initial']
    path = root/receipt['path']
    evidence.check(path/'index.json',receipt['index'])
    evidence.check(path/'payload.zst',receipt['payload'])
    raw = dict(unpack(path))
    assert sha256(raw['manifest.json']).hexdigest()==receipt['manifest']
    obs, = [x for x in trace if x['kind']=='floor_prior']
    assert obs['phase']=='VERIFY_FREE_SPACE'
    step = int(obs['tick'])
    assert step%20==0 and step<=int(row['steps'])
    position = raw['truth/replay.npz']['qpos'][step//20]
    assert np.array_equal(position[t.qa],raw['sensor/physics.npz']['q'][step-1])
    t.d.qpos[:] = position
    t.m.cam_pos[t.top,1] = float(obs['shift'])
    t.mj.mj_forward(t.m,t.d)
    prior = restore_prior(obs)
    expected = [x for x in trace if x['kind']=='centered']
    assert expected and expected[0]['index']=='2'
    delta = []
    for scan in expected:
        clouds = crop(t,r,seed,int(scan['index']),prior.center)
        info,b = bank.scan.measure(clouds,prior)
        assert scan['status']==('clear' if b is not None else 'veto')
        assert int(scan['raised'])==info['raised']
        delta.append(abs(float(scan['hole_mm'])-info['hole_mm']))
    assert max(delta)<1e-6,(seed,delta)
    d,_,_ = bank.distances(clouds,prior,info)
    tic = perf_counter()
    rows = probe(t,r,seed,prior,targeted=target_cells(d))
    assert rows[0]['single']==int(row['fresh'] or 0)
    print('OCC',seed,len(rows),round(perf_counter()-tic,2),flush=True)
    return dict(seed=seed,tick=step,diff_mm=max(delta),empty_mm=info['hole_mm'],
                payload=receipt['payload'],count=len(rows),commands=0),rows


def worker(jobs):
    with rig() as (t,r,_,_):
        assert t.mj.__version__=='3.3.7'
        return [replay(t,r,job) for job in jobs]


def main():
    pins,roots = evidence.mounts()
    spec = json.loads(Path('replay.json').read_bytes())
    # Identify the parent by numeric hashes, even if other inputs have receipts.csv.
    roots = [p.parent for p in evidence.INPUT.rglob('receipts.csv')
             if sha256(p.read_bytes()).hexdigest()==spec['files']['receipts.csv']]
    root, = roots
    for name,h in spec['files'].items():
        evidence.check(root/name,h)
    trials = evidence.read(root/'trials.csv')
    receipts = evidence.read(root/'receipts.csv')
    trace = evidence.read(root/'sensing.csv')
    jobs = []
    for row in trials:
        subset = [x for x in trace if x['original']==row['original']]
        assert int(row['transfer'] or 0)==sum(x['kind']=='floor_prior' for x in subset)
        if row['transfer']=='1':
            receipt, = [x for x in receipts if x['original']==row['original']]
            jobs.append((row,receipt,subset,root))
    assert jobs
    evidence.save('probe.json',dict(parent=spec,cases=[x[0]['seed'] for x in jobs],
             source={f.name:sha256(f.read_bytes()).hexdigest() for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        results = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    evidence.table('restored.csv',[x for x,_ in results])
    evidence.table('obstacles.csv',[r for _,rows in results for r in rows])


if __name__=='__main__':
    main()
