"""Check grid priors and bin centre error against the simulator only after the first observation."""
from pathlib import Path
import json
import sys
import numpy as np
from phase109_crossalloc import OUT,ROOT,SPAN,prior
from phase109_crossaudit import singles,screen,covers
from phase109_crossgrid import GRID,candidates,STEP


def measure(args):
    from phase09_gates_probe import layout,cam
    t,r,_,_ = args
    for cohort,path in (('single',None),('previous',SPAN/'hidden.json'),('more',OUT/'more.json')):
        facts = {x['id']:x for x in prior.read(OUT/(cohort+'.csv'))}
        for item in singles() if path is None else json.loads(path.read_bytes()):
            scene = layout(item)
            props = scene.props(cam.scene.prop)
            pts = [scene.cube[:2]]
            if path:
                pts.append((item['x'],item['y']))
                props.append(cam.scene.prop('second_block',pts[-1],0))
            with screen(t,item['width'],item['background']=='fixed'):
                t.configure(item['seed'],False)
                t.place(props)
                reading = prior.stationary(t,r,item['seed'])
                assert t.d.time==0.
            fact = facts[item['id']]
            assert reading['certified']==int(fact['certified'])
            assert scene.shape=='round_bin' and covers(GRID,pts)
            points = np.array(pts)
            row = dict(cohort=cohort,id=item['id'],seed=item['seed'],certified=reading['certified'],
                       min_base_mm=1000*np.linalg.norm(points,axis=1).min(),
                       min_bin_mm=1000*np.linalg.norm(points-scene.dest[:2],axis=1).min())
            if path:
                row['separation_mm'] = 1000*np.linalg.norm(points[0]-points[1])
            if reading['certified']:
                center = np.array([reading['x'],reading['y']])
                assert covers(candidates(center),points)
                row.update(sigma_mm=reading['sigma_mm'],error_mm=1000*np.linalg.norm(center-scene.dest[:2]),
                           min_measured_mm=1000*np.linalg.norm(points-center,axis=1).min(),
                           min_cover_margin_mm=1000*(np.linalg.norm(points-center,axis=1).min()-.110-STEP/np.sqrt(2)))
            yield row


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        rows = list(measure(args))
    prior.write(OUT/'margin.csv',rows)
