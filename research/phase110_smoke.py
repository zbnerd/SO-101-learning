"""Post-freeze sensor replay, input equivalence and missed-risk diagnostics."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch

from phase110_data import (ROOT, OUT, cloud, floor_pair, init, initial, local_rig, pan_features,
                           read, take, write)
from phase110_predict import Shadow


def replay(path):
    frozen = json.loads((OUT/'freeze.json').read_bytes())
    models = {task:Shadow(path,task) for task in frozen['chosen']}
    pan = read(OUT/'val_pan.csv')[:8]
    seat = read(OUT/'val_floor.csv')[:2]
    seed = int(pan[0]['seed'])
    assert all(int(row['seed'])==seed for row in pan+seat)
    z,_,_ = init(path/'replay',ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,_,_):
        t.configure(seed,False)
        r.enable_depth_rendering()
        try:
            refs = [take(t,r,copy(t.d),i)[0] for i in range(2)]
            assert initial(t,seed)['accepted']
            q = t.d.qpos[t.qa].copy()
            noise = np.random.default_rng([seed,0,0,91]).normal(0,.00015,refs[0].shape)
            top = cloud(take(t,r,copy(t.d),0),refs[0],noise)
            goal = pan_features(top)[2]
            pairs,_,_,_ = floor_pair(t,r,refs,goal,seed)
        finally:
            r.disable_depth_rendering()
    rows = []
    for task,model in models.items():
        key = task+'_'+model.arch
        packets = [(q,top)] if task=='pan' else [(q,a,b,goal) for a,b in pairs]
        pred = [model(*p) for p in packets]
        gap_err = ''
        if task=='pan':
            delta = np.asarray(pred[0]['contact'])-[float(v[key]) for v in pan]
            gap_err = np.max(abs(np.asarray(pred[0]['gap_mm'])-[float(v[model.arch+'_mm']) for v in pan]))
            assert gap_err<.001
        else:
            delta = np.array([v['occupied'] for v in pred])-[float(v[key]) for v in seat]
        assert abs(delta).max()<1e-5
        timing = []
        for i in range(110):
            before = perf_counter()
            model(*packets[i%len(packets)])
            if i>=10:
                timing.append((perf_counter()-before)*1000)
        rows.append(dict(seed=seed,task=task,network=model.arch,comparisons=len(delta),
                         max_abs_probability=abs(delta).max(),max_abs_mm=gap_err,
                         repeats=len(timing),p50_ms=np.median(timing),p95_ms=np.percentile(timing,95)))
    write(OUT/'inference.csv',rows)


def visibility(path):
    """An upper bound for a deterministic classifier on the paired dataset."""
    frozen = json.loads((OUT/'freeze.json').read_bytes())
    rows,missed = [],[]
    for split in ('val','test'):
        with np.load(path/(split+'.npz')) as data:
            pts,img,raw,ids = (data[k] for k in ('floor_pts','floor_img','changed','seed'))
        floor = read(OUT/(split+'_floor.csv'))[1::2]
        assert np.array_equal(ids,[int(r['seed']) for r in floor])
        pc = np.any(pts[:,0]!=pts[:,1],axis=-1).sum(-1)
        grid = np.any(img[:,0]!=img[:,1],axis=2).sum((-1,-2))
        for n,task in [(1,'top'),(2,'dual')]:
            assert frozen['chosen'][task]=='fourier'
            p = np.array([float(r[task+'_fourier']) for r in floor])
            missing = p<.5
            blind = raw[:,:n].sum(1)==0
            same = pc[:,:n].sum(1)==0
            assert not (blind&~same).any()
            rows.append(dict(split=split,task=task,pairs=len(p),same_depth=blind.sum(),
                             same_grid=(grid[:,:n].sum(1)==0).sum(),same_cloud=same.sum(),
                             best_possible_cloud_correct=2*len(p)-same.sum(),
                             misses=missing.sum(),blind=(missing&blind).sum(),
                             sampling=(missing&~blind&same).sum(),distinct=(missing&~same).sum()))
            for i in np.flatnonzero(missing):
                missed.append(dict(split=split,task=task,seed=ids[i],prob=p[i],insert_mm=floor[i]['insert_mm'],
                                   pixels=raw[i,:n].sum(),changed_rows=pc[i,:n].sum(),
                                   reason='depth' if blind[i] else 'sampling' if same[i] else 'distinct'))
    write(OUT/'visibility.csv',rows)
    write(OUT/'missed_floor.csv',missed)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('folder',type=Path)
    folder = parser.parse_args().folder.resolve()
    torch.set_num_threads(1)
    visibility(folder)
    replay(folder)
