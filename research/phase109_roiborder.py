"""Isolate off-axis discrepancies on a static scene with the robot at HOME."""
from copy import copy
from pathlib import Path
import sys
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import read,write
from phase109_book import roi_parent
from phase109_roialloc import OUT


def inspect(t,r):
    from phase09_gates_probe import layout,cam
    from phase109_occlude import restore_prior
    import phase109_roi as roi
    all_rows = []
    for job in ('roia','roib','roic'):
        subset = read(OUT/job/'views.csv')
        cases = {x['seed']:x['parent'] for x in read(OUT/job/'cases.csv')}
        for row in subset:
            if row['subset']!='empty' or not int(row['tile_over_50um']):
                continue
            seed = row['seed']
            parent = roi_parent(cases[seed])
            trial, = [x for x in read(parent/'trials.csv') if x['seed']==seed]
            obs, = [x for x in read(parent/'sensing.csv')
                    if x['original']==trial['original'] and x['kind']=='floor_prior']
            prior = restore_prior(obs)
            t.configure(int(seed),False)
            t.place(layout(trial).props(cam.scene.prop))
            d = copy(t.d)
            pos,R = roi.bank.pose(int(row['angle']),1 if prior.center[1]>=0 else -1)
            d.cam_xpos[t.top],d.cam_xmat[t.top] = pos,R.ravel()
            r.update_scene(d,camera='top',scene_option=t.opts)
            bounds = tuple(int(row[k]) for k in ('left','top','right','bottom'))
            assert bounds==roi.window(prior,pos,R,float(t.m.cam_fovy[t.top]))
            x,y,u,v = bounds
            frame = roi.read(t,r,(0,0,roi.W,roi.H))
            part = roi.read(t,r,bounds)
            assert np.array_equal(part,frame[y:v,x:u])
            tile = roi.read(t,r,bounds,True)
            delta = abs(part-tile)
            i,j = np.unravel_index(delta.argmax(),delta.shape)
            a,b = y+i,x+j
            window = frame[max(a-1,0):a+2,max(b-1,0):b+2]
            far = roi.metric(np.zeros((1,1),np.float32),t.m)[0,0]
            all_rows.append(dict(seed=seed,angle=row['angle'],commands=0,u=b,v=a,
                arrival_max_m=row['tile_delta_m'],home_max_m=delta[i,j],roi_error_m=0,
                full_m=part[i,j],tile_m=tile[i,j],far_m=far,
                has_background=int(max(part[i,j],tile[i,j])==far),
                local_min_m=window.min(),local_max_m=window.max(),
                neighborhood_span_m=np.ptp(window),over_50um=(delta>.00005).sum()))
    return all_rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,_,_):
        results = inspect(t,r)
    write(OUT/'border.csv',results)
    print(len(results),sum(r['has_background'] for r in results))
