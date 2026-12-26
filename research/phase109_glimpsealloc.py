"""Independent diagnostic scenes under the same sensor-only selection as the ROI run."""
from pathlib import Path
import sys

from phase109_roialloc import ROOT, OUT as ROI, history, qualifies, fixture, stationary, check
from phase109_viewgrid import init, local_rig, read, write
from phase109_recovery_score import save

OUT = ROOT/'results/phase10-glimpse-v1'
RANDOM = range(6091000,6091024,2)
POSITIVE = range(6093000,6093600,2)


def verify(random,screen):
    assert random == [fixture(s) for s in RANDOM]
    assert [int(r['seed']) for r in screen] == list(POSITIVE[:len(screen)])
    assert all(qualifies(x)==int(x['include']) and fixture(int(x['seed']))['scene']==x['scene']
               for x in screen)
    selected = [fixture(int(x['seed'])) for x in screen if int(x['include'])]
    assert len(selected)==12 and int(screen[-1]['include'])
    for k in ('seed','scene'):
        used = {str(x[k]) for fn in (*history(),ROI/'screen.csv',ROI/'roinew/trials.csv') for x in read(fn)}
        keys = {str(x[k]) for x in random+screen}
        assert len(keys)==len(random)+len(screen) and keys.isdisjoint(used)
    return selected


def assign(args):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    from phase09_gates_control import view
    t,r,_,_ = args
    random = [fixture(s) for s in RANDOM]
    screen = []
    for s in POSITIVE:
        item = fixture(s)
        scene = layout(item)
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop))
        before = stamp(t,scene.shape)
        a = stationary(t,r,s)
        row = dict(item,initial=before,gate='unknown',**a)
        if a['certified']:
            with view.shift(t,view.CAMERAS[a['selected']]):
                _,(b,status) = view.observe(t,r,s,0)
                row['gate'] = check(b if status=='clear' else None,0.)['status']
        row['include'] = int(qualifies(row))
        screen.append(row)
        assert before==stamp(t,scene.shape) and t.d.time==0
        if sum(x['include'] for x in screen)==12:
            break
    positive = verify(random,screen)
    OUT.mkdir(exist_ok=True)
    write(OUT/'screen.csv',screen)
    save(OUT/'fixtures.json',dict(random=random,positive=positive))
    print('screened',len(screen),'retained',len(positive))


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        assign(args)
