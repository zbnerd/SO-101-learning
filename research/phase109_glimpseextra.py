"""An additional sensor-only stratum. No classifier labels or outcome-based selection."""
from pathlib import Path
import sys
from phase109_glimpsealloc import (OUT,ROOT,RANDOM,history,ROI,init,local_rig,read,write,save,
                                  fixture,check,stationary)
from phase109_glimpsefront import outside,witness
from phase109_viewgrid import footprint

RANGE = range(6101000,6102000,2)


def eligible(x):
    return (x['gate']=='continue_checks' and int(x['orphan'])==0 and int(x['request'])==1
            and ((int(x['count'])==1 and int(x['top_n'])==0) or
                 (int(x['count'])==2 and int(x['small_high'])>0 and int(x['small_px'])<=36)))


def verify(rows):
    assert [int(r['seed']) for r in rows]==list(RANGE[:len(rows)])
    assert all(int(r['include'])==eligible(r) and fixture(int(r['seed']))['scene']==r['scene'] for r in rows)
    for key in ('seed','scene'):
        prior = {str(r[key]) for p in (*history(),ROI/'screen.csv',ROI/'roinew/trials.csv',OUT/'screen.csv')
                 for r in read(p)} | {str(fixture(s)[key]) for s in RANDOM}
        ids = {str(r[key]) for r in rows}
        assert len(ids)==len(rows) and ids.isdisjoint(prior)
    keep = [fixture(int(r['seed'])) for r in rows if int(r['include'])]
    assert len(keep)==8 and int(rows[-1]['include'])
    return dict(occlusion=keep)


def screen(args):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    from phase09_compare import stamp
    t,r,_,_ = args
    rows = []
    for s in RANGE:
        item = fixture(s)
        scene = layout(item)
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop))
        before = stamp(t,scene.shape)
        a = stationary(t,r,s)
        row = dict(item,initial=before,gate='unknown',**a)
        if a['certified']:
            with view.shift(t,view.CAMERAS[a['selected']]):
                packet,(b,status) = view.observe(t,r,s,0)
                row['gate'] = check(b if status=='clear' else None,0.)['status']
                if row['gate']=='continue_checks':
                    front,top = outside(packet,b.center)
                    row.update(**footprint(packet),top_n=len(top),front_n=len(front),
                               request=int(witness(front,top) is not None))
        row['include'] = int(eligible(row))
        assert t.d.time==0 and before==stamp(t,scene.shape)
        rows.append(row)
        if row['include']:
            print(s,len(rows),sum(x['include'] for x in rows),flush=True)
        if sum(x['include'] for x in rows)==8:
            break
    write(OUT/'challenge.csv',rows)
    save(OUT/'challenge.json',verify(rows))


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        screen(args)
