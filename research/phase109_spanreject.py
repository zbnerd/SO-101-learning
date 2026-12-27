"""Post-mortem only. Trace rejected plans to the original unmodified sweep certificates."""
from collections import Counter
import numpy as np
from phase109_firstgate import gap_mm
from phase109_spanalloc import OUT,TWIN
from phase109_recovery_score import read,write


def shoulder(row,pan):
    xy = [float(row['center_x']),float(row['center_y'])]
    pad = float(row['pad_mm'])
    # AuditEnvelope uses unsigned distance to the solid before subtracting the pad.
    return np.maximum(-pad,gap_mm(xy,pan,float(row['radius_mm'])+pad))


def common_angle(rows):
    start,goal = np.array([[float(r['pan_start']),float(r['pan_goal'])] for r in rows]).T
    left,right = np.minimum(start,goal).max(),np.maximum(start,goal).min()
    if left>right:
        return {}
    for r in rows:
        assert r['link']=='shoulder' and r['geom']=='9' and r['round_shell']=='1'
        assert 0<=float(r['witness_z'])*1000<=float(r['shell_height_mm'])
        assert abs(shoulder(r,float(r['pan']))-float(r['upper_mm']))<1e-6
    # A single negative sample for every path is enough. A nonnegative grid proves nothing.
    angles = np.linspace(left,right,1001)
    worst = np.max([shoulder(r,angles) for r in rows],axis=0)
    i = np.argmin(worst)
    return dict(left_rad=left,right_rad=right,shared_rad=angles[i],max_gap_mm=worst[i])


def proof(path,seed):
    trial, = [x for x in read(path/'trials.csv') if x['seed']==seed]
    assert trial['reason']=='approach_tamp_unverified' and trial['failure']=='PLAN_APPROACH'
    def rows(name):
        return [x for x in read(path/name) if x['original']==trial['original']]
    options = rows('options.csv')
    sweeps = [r for r in rows('sensing.csv') if r['kind']=='sweep']
    assert all(r['forecast']=='1' and r['planned']=='0' for r in sweeps)
    assert all(r['selected']=='0' for r in options)
    counts = Counter(r['reason'] for r in options)
    assert counts==Counter('carry_'+r['status'] for r in sweeps)+Counter(approach_rate=counts['approach_rate'])
    start = [r for r in sweeps if r['status']=='initial_interference']
    env = [r for r in sweeps if r['status']=='envelope']
    assert len(start)+len(env)==len(sweeps)
    result = dict(seed=seed,choices=trial['n_choices'],records=len(options),rate=counts['approach_rate'],
                  initial=len(start),envelope=len(env))
    if start:
        result.update(best_start_mm=max(float(r['start_mm']) for r in start),
                      sweep_links='|'.join(sorted({r['link'] for r in start})))
    if env:
        result.update(common_angle(env))
    return result


def rejected():
    for pair in read(OUT/'paired.csv'):
        if pair['stop']!='approach_tamp_unverified':
            continue
        job,source = pair['job'],pair['source']
        row = proof(OUT/job,pair['seed'])
        assert row==proof((OUT if source=='spanbase' else TWIN)/source,pair['seed'])
        yield dict(job=job,**row)


if __name__=='__main__':
    write(OUT/'rejected.csv',list(rejected()))
