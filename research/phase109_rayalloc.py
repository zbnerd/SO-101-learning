"""Freeze unfiltered and sensor-screened scenes before running either policy."""
from pathlib import Path
import sys
from phase109_viewalloc import fixture,stationary,check
from phase109_viewgrid import ROOT, OUT as VIEWS, FIRST, init,local_rig,read,write
from phase109_recovery_score import save

OUT = ROOT/'results/phase10-rays-v1'


def qualifies(row):
    return (row['gate']=='continue_checks' and float(row['y'])>=.150)


def assign(args):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    t,r,_,_ = args
    random = [fixture(s) for s in range(6041000,6041024,2)]
    positive,screen = [],[]
    for s in range(6043000,6043600,2):
        item = fixture(s)
        scene = layout(item)
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop))
        before = stamp(t,scene.shape)
        a = stationary(t,r,s)
        row = dict(item,initial=before,gate='unknown',**a)
        if a['certified']:
            from phase09_gates_control import view
            with view.shift(t,view.CAMERAS[a['selected']]):
                _,(b,status) = view.observe(t,r,s,0)
                row['gate'] = check(b if status=='clear' else None,0.)['status']
        row['include'] = int(qualifies(row))
        screen.append(row)
        if row['include']:
            positive.append(item)
            print(len(screen),len(positive),s,a['y'],flush=True)
        assert before==stamp(t,scene.shape) and t.d.time==0
        if len(positive)==12:
            break
    assert len(positive)==12
    for k in ('seed','scene'):
        used = {str(x[k]) for fn in (ROOT/'results/phase10-precheck-v1/screen.csv',ROOT/'results/phase10-precheck-v1/prenew/trials.csv',FIRST/'first19.csv',FIRST/'alloc.csv',VIEWS/'screen.csv',
                VIEWS/'viewnew/trials.csv',ROOT/'results/phase10-solo-v1/screen.csv',ROOT/'results/phase10-solo-v1/solonew/trials.csv',
                ROOT/'results/phase10-floor-v1/screen.csv',
                ROOT/'results/phase10-floor-v1/floornew/trials.csv') for x in read(fn)}
        keys = {str(x[k]) for x in random+screen}
        assert len(keys)==len(random)+len(screen) and keys.isdisjoint(used)
    OUT.mkdir(exist_ok=True)
    write(OUT/'screen.csv',screen)
    save(OUT/'fixtures.json',dict(random=random,positive=positive))


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        assign(args)
