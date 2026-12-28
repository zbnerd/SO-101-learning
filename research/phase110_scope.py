"""Recount 9o and 10.9 completions. Check the 10.10 starting distribution independently."""
from unittest.mock import patch

import numpy as np

from phase09_payload_protocol import fingerprint
import phase09_sight_protocol as layouts
from phase110_data import ROOT, OUT, read, write


def summarize():
    prior = read(ROOT/'results/phase09-range-v1/trials.csv')
    rows = []
    for group in ('oA','oB','oC','oD'):
        trials = [r for r in prior if r['group']==group and r['policy']=='fsm']
        assert len(trials)==30
        rows.append(dict(run='9o',group=group,n=len(trials),
                         round_bin=sum(r['shape']=='round_bin' for r in trials),
                         square_bin=sum(r['shape']=='square_bin' for r in trials),
                         complete=sum(int(r['complete']) for r in trials),
                         strict=sum(int(r['strict_complete']) for r in trials)))
    fresh = [r for r in read(ROOT/'results/phase10-shade-v1/paired.csv') if r['cohort']=='fresh']
    assert len(fresh)==30 and len(set(r['scene'] for r in fresh))==30
    for key in ('base','new'):
        assert all(r[key+'_strict_complete']==r[key+'_arrival_home'] for r in fresh)
        rows.append(dict(run='10.9-shade-'+key,group='both',n=len(fresh),round_bin=len(fresh),
                         square_bin=0,complete=sum(int(r[key+'_complete']) for r in fresh),
                         strict=sum(int(r[key+'_strict_complete']) for r in fresh)))
    output = []
    for tag,data in [('10.9',fresh),('10.10',[r for r in read(OUT/'test_draws.csv') if int(r['used'])])]:
        for r in data:
            seed = int(r['seed'])
            with patch.dict(layouts.START,both=seed):
                scene = layouts.layout('both',seed)
            assert scene.shape=='round_bin' and fingerprint(scene)==r['scene']
            xy = np.array([*scene.cube[:2],*scene.dest[:2]])*1000
            if tag=='10.9':
                np.testing.assert_allclose(xy,[float(r[k+'_mm']) for k in ('cube_x','cube_y','dest_x','dest_y')])
            output.append(dict(run=tag,seed=seed,scene=r['scene'],cube_x_mm=xy[0],cube_y_mm=xy[1],
                               dest_x_mm=xy[2],dest_y_mm=xy[3]))
    test = [r for r in output if r['run']=='10.10']
    for prefix in ('cube','dest'):
        assert len(set((r[prefix+'_x_mm'],r[prefix+'_y_mm']) for r in test))==len(test)==1600
    rows.append(dict(run='10.10-offline',group='both',n=len(test),round_bin=len(test),
                     square_bin=0,complete='',strict=''))
    return rows,output


if __name__=='__main__':
    summary,coordinates = summarize()
    write(OUT/'scope.csv',summary)
    write(OUT/'both.csv',coordinates)
