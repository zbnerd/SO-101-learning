"""Post-hoc rate diagnostic. No policy changes, no actuator commands."""
import sys
from pathlib import Path
import numpy as np
from phase110_direct import calibration, replay, OUT, write, read


def rates(angles):
    # Internal differences only. No padding, HOME, final hold or gripper.
    return np.stack([np.max(abs(np.diff(angles[:, :, :5], n=k, axis=1)), axis=(1, 2))*30**k
                     for k in (1, 2, 3)], axis=1)


def compare(root):
    from phase09_pinch import MAX_RATE
    cal = calibration(root/'lerobot_calibration.py')
    with np.load(root/'example_rgb.npz') as camera, np.load(root/'example_state.npz') as state:
        assert np.array_equal(camera['target'], state['target'])
        datasets = {'expert':camera['target'], 'state':state['output'], 'rgb':camera['output']}
    records = []
    for name,raw in datasets.items():
        val = rates(replay.to_angles(cal, raw.reshape(-1,6)).reshape(raw.shape))
        for k,tag in enumerate(('v','a','jerk')):
            low,med,high = np.quantile(val[:,k],[.05,.5,.95])
            records.append(dict(group='real_held',method=name,metric=tag,n=len(val),p05=low,p50=med,p95=high,
                           limit=MAX_RATE[k],within=int((val[:,k]<=MAX_RATE[k]).sum()),
                           all_within=int((val<=MAX_RATE).all(1).sum())))
    cases = read(OUT/'direct.csv')
    for name in ('state','rgb'):
        subset = [v for v in cases if v['model']==name]
        val = np.asarray([[float(v['internal_'+k]) for k in ('v','a','jerk')] for v in subset])
        for k,tag in enumerate(('v','a','jerk')):
            low,med,high = np.quantile(val[:,k],[.05,.5,.95])
            records.append(dict(group='sim_home',method=name,metric=tag,n=len(val),p05=low,p50=med,p95=high,
                           limit=MAX_RATE[k],within=int((val[:,k]<=MAX_RATE[k]).sum()),
                           all_within=int((val<=MAX_RATE).all(1).sum())))
    write(OUT/'smoothness.csv',records)


if __name__=='__main__':
    compare(Path(sys.argv[1]))
