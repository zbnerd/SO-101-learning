"""Frozen, no-command HOME snapshots. Truth and geometry labels enter only after observation."""
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

from phase109_collect import ROOT,init,local_rig,digest
from phase109_recovery_score import read,write,save
from phase09_payload_protocol import old,fingerprint

OUT = ROOT/'results/phase10-first-v1'
PRIOR = ROOT/'results/phase10-posture-v1/postbase'


def assign():
    rows = []
    for part,first in [('measure',5950000),('check',5960000)]:
        for j,group in enumerate(('narrow','bin','both'),1):
            start = first+1000*j
            for seed in range(start,start+100,2):
                with patch.dict(old.START,{group:seed}):
                    scene = old.layout(group,seed)
                rows.append(dict(part=part,group=group,seed=seed,scene=fingerprint(scene)))
    assert len(rows)==len({s['seed'] for s in rows})==len({s['scene'] for s in rows})==300
    return rows


def wall_radius(t):
    m,d = t.m,t.d
    center = d.body('round_bin').xpos[:2]
    walls = np.flatnonzero(m.geom_bodyid==m.body('round_bin').id)
    assert len(walls)==33
    corners = np.array(list(product((-1,1),repeat=2)))
    radii = []
    for g in walls:
        offset = d.geom_xpos[g,:2]-center
        assert abs(d.geom_xmat[g,8])>1-1e-12
        if m.geom_type[g]==t.mj.mjtGeom.mjGEOM_BOX:
            xy = (corners*m.geom_size[g,:2])@d.geom_xmat[g].reshape(3,3)[:2,:2].T
            radii.append(np.linalg.norm(xy+offset,axis=1).max())
        else:
            assert m.geom_type[g]==t.mj.mjtGeom.mjGEOM_CYLINDER
            radii.append(np.linalg.norm(offset)+m.geom_size[g,0])
    return 1000*max(radii)


def stationary(t,r,seed):
    """Call exactly the old first acquire(0). Stop before any LOOK or target classifier."""
    from phase09_gates_control import Trial,view,motion,Stop
    from phase109_shell import certified
    log = {}
    original = view.observe

    def observe(table,renderer,s,i,*args,**kw):
        result = original(table,renderer,s,i,*args,**kw)
        b,status = result[1]
        prefix = {0:'top',100:'minus',200:'plus'}[i]
        log[prefix+'_status'] = status
        if b is not None:
            log.update({prefix+'_'+k:v for k,v in dict(name=b.name,coverage=b.coverage,
                       x=b.center[0],y=b.center[1],r_mm=max(b.outer)*500).items()})
        return result

    with ExitStack() as stack:
        probe = SimpleNamespace(c=SimpleNamespace(state='OBSERVE'),label='F',stack=stack,
                                observed=lambda **kw:None,sim=0.,looks=[],views=[])
        stack.enter_context(patch.object(view,'observe',observe))
        stack.enter_context(patch.object(motion,'turn',side_effect=Stop('look_required')))
        try:
            _,(b,status) = Trial.sense(probe,t,r,seed,0)
        except Stop as exc:
            b,status = None,str(exc)
        chosen = probe.views[0] if probe.views else {}
        row = dict(status=status,reason=chosen.get('why'),selected=chosen.get('selected'),
                   certified=int(b is not None and certified(b)),**log)
        if b is not None:
            row.update(name=b.name,x=b.center[0],y=b.center[1],r_mm=max(b.outer)*500,
                       coverage=b.coverage,sigma_mm=b.uncertainty*1000)
        return row


def run(args,items):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    t,r,_,_ = args
    rows = []
    for i,item in enumerate(items):
        seed = int(item['seed'])
        scene = layout(item)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        before = stamp(t,scene.shape)
        assert before==item.get('initial',before)
        sample = stationary(t,r,seed)
        assert before==stamp(t,scene.shape) and t.d.time==0
        radius = wall_radius(t)
        assert scene.shape=='round_bin' and abs(radius-104.5032115271364)<1e-8
        row = dict(part=item.get('part','prior'),group=item['group'],seed=seed,scene=item['scene'],
                   initial=before,issued=0,**sample,truth_x=scene.dest[0],truth_y=scene.dest[1],
                   truth_r_mm=radius)
        if sample['certified']:
            delta = (np.array([sample['x'],sample['y']])-scene.dest[:2])*1000
            radial = sample['r_mm']-radius
            row.update(dx_mm=delta[0],dy_mm=delta[1],center_mm=np.linalg.norm(delta),
                       radial_mm=radial,abs_radial_mm=abs(radial),vs_prior_mm=sample['r_mm']-105,
                       outside_mm=np.linalg.norm(delta)-radial)
        rows.append(row)
        if (i+1)%50==0 or i<19:
            print(i+1,seed,row['status'],row.get('top_status'),row.get('selected'),
                  row.get('center_mm'),flush=True)
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    new = assign()
    frozen = OUT/'alloc.csv'
    if not frozen.exists():
        write(frozen,new)
    assert read(frozen)==[{k:str(v) for k,v in r.items()} for r in new]
    if len(sys.argv)>1:
        z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
        with local_rig(z,False) as args:
            write(OUT/'first19.csv',run(args,read(PRIOR/'trials.csv')))
            write(OUT/'observations.csv',run(args,new))
