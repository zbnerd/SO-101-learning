"""Stationary diagnostic only. Add one overhead view to the original three for uncertified bins."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
from phase109_crossalloc import ROOT,OUT,prior
from phase109_crossaudit import singles,screen
from phase109_firstgate import check
from phase109_crossgrid import initial,residual,capture,bound
from phase109_diameter import decision
from phase109_glimpsefront import outside

# Same offset family as the previous stationary camera study.
OFFSETS = (-240,-180,-120,-60,60,120,180,240)


def evaluate_bins(args):
    from phase09_gates_probe import layout,cam,hide_robot
    from phase09_gates_control import view,VETO
    from phase109_shell import certified
    t,r,_,_ = args
    unknown = {x['seed'] for x in prior.read(OUT/'single.csv') if x['gate']=='unknown'}
    with screen(t,30,True):
        for item in singles():
            if item['id'] not in unknown:
                continue
            seed = item['seed']
            t.configure(seed,False)
            t.place(layout(item).props(cam.scene.prop))
            old = t.d.qpos.copy()
            keys = view.SETS['TSS']
            base = view.acquire(t,r,seed,0,keys)
            first,why = view.fuse(base,keys)
            assert first is None and base['top'][1][1]!='clear'
            meta = dict(seed=seed,**{k:base[k][1][1] for k in keys},reason=why['why'])
            with hide_robot(t):
                _,(_,meta['no_arm_top']) = view.observe(t,r,seed,0)
            for axis,mm in product(('y','x'),OFFSETS):
                row = dict(meta,axis=axis,offset_mm=mm,ready=0)
                if why['why'] in VETO or meta['top'] in VETO:
                    yield dict(row,status='prior_veto')
                    continue
                more = keys+('extra',)
                delta = np.array([mm/1000.,0.,0.]) if axis=='x' else np.array([0.,mm/1000.,0.])
                pos = t.m.cam_pos[t.top].copy()
                try:
                    t.m.cam_pos[t.top] = pos+delta
                    t.mj.mj_forward(t.m,t.d)
                    packet,obs = view.observe(t,r,seed,300)
                    depth,c = packet[0]['top']
                    assert np.isfinite(depth).all() and np.linalg.norm(c.origin-[.13,0.,.87]-delta)<.001
                    assert abs(c.fovy-48)<1e-5 and abs(c.rotation[2,2]-1)<1e-6
                    readings = dict(base,extra=(packet,obs,*view.points(packet)))
                    fused,info = view.fuse(readings,more)
                finally:
                    t.m.cam_pos[t.top] = pos
                    t.mj.mj_forward(t.m,t.d)
                row.update(extra=readings['extra'][1][1],status=info['why'])
                if fused:
                    packet,(b,status) = fused
                    assert status=='clear'
                    gate = check(b,0.)
                    row.update(selected=info['selected'],sigma_mm=1000*b.uncertainty,status=gate['status'])
                    if certified(b) and gate['status']=='continue_checks':
                        if b.uncertainty>.004:
                            row.update(status='uncertainty')
                        else:
                            d = decision(*outside(packet,b.center))
                            row.update(diameter_mm=d.get('diameter_mm'),status=d['status'])
                            if d['status']=='continue_checks':
                                cells = initial(packet,b.center)
                                for a in (270,90):
                                    cells = residual(cells,capture(t,r,seed,a))
                                    row.update(bound(cells))
                                    if row['status']!='unseen_space':
                                        break
                                row['ready'] = int(row['status']=='continue_checks')
                assert t.d.time==0 and np.array_equal(old,t.d.qpos)
                yield row


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        prior.write(OUT/'bin.csv',list(evaluate_bins(args)))
