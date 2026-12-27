"""Independent static reconstruction of candidate centres. Labels and true poses for scoring only."""
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from phase109_crossalloc import ROOT,OUT,SPAN,prior
from phase109_crossgrid import VIEWS,pose,capture,bound,initial,residual,STEP
from phase109_spanrays import blocked_pixels
from phase109_spanscreen import screen
from phase109_firstgate import check
from phase109_glimpsefront import outside
from phase109_diameter import decision


def singles():
    previous = [prior.fixture(int(x['seed'])) for x in prior.read(SPAN/'paired.csv')]
    new = [v for group in json.loads((OUT/'fixtures.json').read_bytes()).values() for v in group]
    assert len(previous)==104 and len(new)==24
    return [dict(x,id=str(x['seed']),width=30,background='fixed') for x in previous+new]


def labels(t,r,angle,view='top'):
    data = copy(t.d)
    if angle is not None:
        origin,R = pose(angle)
        data.cam_xpos[t.top],data.cam_xmat[t.top] = origin,R.ravel()
    r.enable_segmentation_rendering()
    try:
        r.update_scene(data,camera=view,scene_option=t.opts)
        seg = r.render()
        ids = np.where(seg[...,1]==t.mj.mjtObj.mjOBJ_GEOM,seg[...,0],-1)
    finally:
        r.disable_segmentation_rendering()
    return [np.isin(ids,t.geoms[k]) for k in ('block','second_block')]


def named(cells,key):
    r = bound(cells)
    return {key+'_'+k:v for k,v in r.items()}


def covers(cells,points):
    return all((np.abs(cells-xy).max(axis=1)<=STEP/2+1e-9).any() for xy in points)


def evaluate(args,item,cohort,illustrate=None):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    t,r,_,_ = args
    seed = item['seed']
    scene = layout(item)
    props = scene.props(cam.scene.prop)
    points = [scene.cube[:2]]
    if cohort!='single':
        points.append((item['x'],item['y']))
        props.append(cam.scene.prop('second_block',points[-1],0))
    t.configure(seed,False)
    t.place(props)
    before = t.d.qpos.copy()
    s = prior.stationary(t,r,seed)
    info = dict(id=item['id'],cohort=cohort,seed=seed,width=item['width'],background=item['background'],
                certified=s['certified'],selected=s['selected'])
    key = s['selected'] or 'top'
    packet,(b,_) = view.acquire(t,r,seed,0,view.SETS['TSS'])[key][:2]
    info.update(blocked=blocked_pixels(packet),gate='unknown')
    if s['certified']:
        info['gate'] = check(b,0.)['status']
        center = np.array([s['x'],s['y']])
        front,top = outside(packet,center)
        info.update(decision(front,top))
        cells = initial(packet,center)
        info.update(named(cells,'base'))
        assert covers(cells,points),item['id']
        sensors = {}
        for angle in VIEWS:
            sensor = capture(t,r,seed,angle)
            sensors[angle] = sensor
            remaining = residual(cells,sensor)
            info.update(named(remaining,'a'+str(angle)))
            assert covers(remaining,points),(item['id'],angle)
            if angle in (270,90):
                info['digest_'+str(angle)] = sha256(sensor[0].tobytes()).hexdigest()
        first = residual(cells,sensors[270])
        final = residual(first,sensors[90])
        info.update(named(final,'both'))
        assert covers(final,points),item['id']
        if illustrate:
            illustrate(t,r,cells,first,final,points,info)
    if cohort!='single':
        with view.shift(t,view.CAMERAS[key]):
            for k in ('top','front'):
                a,d = labels(t,r,None,k)
                info[k+'_original'],info[k+'_added'] = int(a.sum()),int(d.sum())
        for angle in VIEWS:
            a,d = labels(t,r,angle)
            info[f'original_{angle}'],info[f'added_{angle}'] = int(a.sum()),int(d.sum())
    assert np.array_equal(before,t.d.qpos) and t.d.time==0
    return info


def audit(args,cohort):
    if cohort=='single':
        fixtures = singles()
    else:
        fixtures = json.loads(((SPAN/'hidden.json') if cohort=='previous' else OUT/'more.json').read_bytes())
    data = []
    for item in fixtures:
        with screen(args[0],item['width'],item['background']=='fixed'):
            info = evaluate(args,item,cohort)
        data.append(info)
        if len(data)%10==0:
            print(cohort,len(data),sum(x.get('both_status')=='continue_checks' for x in data),flush=True)
    prior.write(OUT/(cohort+'.csv'),data)


if __name__=='__main__':
    prior.save(OUT/'control.json',singles())
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        for key in ('previous','more','single'):
            audit(args,key)
