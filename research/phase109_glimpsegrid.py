"""Stationary geometry screen on the nine ROI observation failures, without a classifier."""
from pathlib import Path
import sys
from phase109_glimpsealloc import ROI,OUT,fixture,read,write,init,local_rig,ROOT
from phase109_viewgrid import footprint

CENTERS = (0,-60,60,-120,120,-180,180,-240,240)


def measure(args):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view,aligned
    from phase09_compare import stamp
    from phase109_firstgate import check
    t,r,_,_ = args
    rows = []
    for row in read(ROI/'roinew/trials.csv'):
        if row['reason'] not in ('target_scene','blind_zone','target_not_observed'):
            continue
        s = int(row['seed'])
        scene = layout(fixture(s))
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop))
        assert stamp(t,scene.shape)==row['initial']
        for center in CENTERS:
            valid = []
            for y in (center,center-43,center+43):
                with view.shift(t,y/1000):
                    packet,(b,status) = view.observe(t,r,s,75)
                    assert aligned(packet,y/1000)
                    obj = footprint(packet)
                    gate = check(b if status=='clear' else None,0.)
                    visible = (obj['count']==2 and not obj['orphan'] and
                               all(not obj[k] for k in ('small_high','large_high','small_edge','large_edge')))
                    ok = visible and gate['status']=='continue_checks'
                    valid.append(ok)
                    rows.append(dict(seed=s,stop=row['reason'],center=center,y_mm=y,bin=status,
                        shoulder=gate['status'],gap_mm=gate.get('current_mm'),visible=int(visible),
                        eligible=int(ok),**obj))
            for item in rows[-3:]:
                item['pair'] = int(all(valid[1:]))
            assert stamp(t,scene.shape)==row['initial'] and t.d.time==0
        print(s,'centers', [x['center'] for x in rows[-27::3] if x['pair']],
              'visible',[x['y_mm'] for x in rows[-27:] if x['visible']],flush=True)
    assert len(rows)==9*len(CENTERS)*3
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'grid.csv',measure(args))
