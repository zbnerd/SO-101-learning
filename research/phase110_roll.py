"""Local CPU closed loops with the original observation forest, planner, supervisor and scorer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import multiprocessing as mp

import numpy as np

from phase110_layouts import ROOT, OUT, MODELS, open_rig, digest, save, write
from phase110_predict import Shadow

ARMS = ('base','geometry','learned')
SOURCES = ('layouts','camera','roll','predict','learn','height','data')


def identity():
    frozen = json.loads((MODELS/'freeze.json').read_bytes())
    return dict(starting_commit='3cdf79b8527c526b592107e07db84bdcef87d3e8',
                arms=ARMS,scenes=30,hz=30,physics=600,deadline_s=30,
                metric='held cube, seated last 60, HOME last 15, verified and Strict. All valid draws.',
                policy='Only rank clear, consistent TSS cameras at certified round HOME. Square uses stock.',
                score='geometry counts visible cap returns. learned uses CNN center and count * (1 - abs(top - dual))',
                safety='10.9 Shade Pair, 122 mm nominal simulation, 4.5 mm, precheck and ROI unchanged',
                fixtures=digest(OUT/'fixtures.json'),draws=digest(OUT/'draws.csv'),
                model_freeze=digest(MODELS/'freeze.json'),models=frozen['chosen'],
                detector=json.loads((ROOT/'results/phase10-shade-v1/shadebase/mounts.json').read_bytes())['region'],
                code={k:digest(ROOT/'research'/('phase110_'+k+'.py')) for k in SOURCES})


def worker(spec):
    root,number,indices,arms,pilot = spec
    work = root/('pilot' if pilot else 'worker')/str(number)
    open_rig(work,root/'weights/depth.joblib')
    from phase109_gaprun import post
    import phase109_span as span
    from phase109_sim import worker as execute
    from phase109_shadepair import Pair
    from phase110_camera import Camera
    from phase09_multi_reach import robot_ids
    import sklearn
    assert sklearn.__version__=='1.6.1'
    post.torch.set_num_threads(1)
    Camera.models = {task:Shadow(root.parent/'p110',task) for task in ('pan','top','dual')}
    items = json.loads((OUT/'fixtures.json').read_bytes())['items']
    if pilot:
        old = json.loads((ROOT/'results/phase10-shade-v1/shadefresh.json').read_bytes())['items']
        items = [x for x in old if x['seed']==6251006]
    mode = post.SPEC['paired'][0]
    export = post.old.ledger.Capture.export
    def audited(tape,row,ev,**kwargs):
        t = tape.t
        ids = np.asarray(tape.contacts).reshape(-1,10)[:,1:3].astype(int)
        touches = np.isin(ids,robot_ids(t.m)).any(axis=1)&np.isin(ids,t.geoms[row['shape']]).any(axis=1)
        row['robot_wall'] = int(touches.sum())
        row['ctrl_sha'] = sha256(np.asarray(tape.actions,dtype='<f8').tobytes()).hexdigest()
        row['q_sha'] = sha256(np.asarray(tape.phys['q'],dtype='<f8').tobytes()).hexdigest()
        return export(tape,row,ev,**kwargs)
    for i in indices:
        x = items[i]
        job = x,dict(track=f"both_{x['seed']}_pilot",scene=x['scene'],initial=x['initial']),mode
        for arm in arms:
            dst = work/arm
            dst.mkdir(parents=True,exist_ok=True)
            marker = dst/(str(x['seed'])+'.json')
            if marker.exists():
                assert json.loads(marker.read_bytes())['lock']==digest(OUT/'lock.json')
                continue
            start = perf_counter()
            Camera.method = arm
            selected = Pair if arm=='base' else Camera
            # Only redirect the legacy worker's output and temporary parent.
            def redirect(name):
                return dst/'raw' if name=='/kaggle/temp/post109' else Path(name)
            with patch.object(post,'OUT',dst), patch.object(post,'Path',redirect), \
                 patch.object(post.old.ledger.Capture,'export',audited),patch.object(span,'Span',selected):
                result, = execute([job])
            trial, = result['trials']
            if trial['shape']!='round_bin':
                result['audit'][0]['box_wall_lower_mm']=''
            result['audit'][0]['robot_bin_contacts']=trial['robot_wall']
            for key,rows in result.items():
                write(dst/(str(x['seed'])+'-'+key+'.csv'),rows)
            save(marker,dict(lock=digest(OUT/'lock.json'),seconds=perf_counter()-start,seed=x['seed'],
                             method=arm,source={k:digest(dst/(str(x['seed'])+'-'+k+'.csv')) for k in result}))
            print('DONE',x['seed'],arm,trial['recovered'],round(perf_counter()-start,1),flush=True)
            if trial['robot_wall'] or any(int(trial[k] or 0) for k in ('collision','drop','wrong','unexpected')):
                raise RuntimeError('safety incident, inspect before continuing')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('mode',choices=['lock','pilot','run'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    opts = parser.parse_args()
    p = opts.folder.resolve()
    lock = OUT/'lock.json'
    if opts.mode=='lock':
        assert not (p/'worker').exists()
        save(lock,identity())
        return
    assert json.loads(lock.read_bytes())==json.loads(json.dumps(identity()))
    if opts.mode=='pilot':
        return worker((p,0,[0],opts.arms,True))
    with ProcessPoolExecutor(opts.workers,mp_context=mp.get_context('spawn')) as pool:
        jobs = [pool.submit(worker,(p,j,list(range(j,30,opts.workers)),opts.arms,False))
                for j in range(opts.workers)]
        for j in jobs:
            j.result()


if __name__=='__main__':
    main()
