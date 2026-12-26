"""Two diagnostic scenes only. Each yaw starts fresh and requires the existing live LOOK authorization."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_viewgrid import OUT,FIRST,read,write,footprint
from phase109_firstgate import check


def run(args,item,angle,refine,audit=None):
    from phase09_compare import Audit,stamp
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view,motion,aligned
    import phase09_gates_ledger as ledger
    from phase10_zone_control import Guided,Stop
    t,r,p,_ = args
    seed = int(item['seed'])
    scene = layout(item)
    t.configure(seed,False)
    t.place(scene.props(cam.scene.prop))
    assert stamp(t,scene.shape)==item['initial']
    a = Guided(*args,seed)
    a.configure('C')
    rows = []
    with TemporaryDirectory() as tmp, patch.object(ledger,'ROOT',Path(tmp)), ExitStack() as stack:
        db = ledger.episode('viewprefix109',seed,item['scene'],'diagnostic','observe')
        a.tape = tape = ledger.Capture(t,a,db)
        tape.audit = Audit(t,scene.shape)
        a.stack = stack
        stack.enter_context(patch.object(cam.servo,'initial',side_effect=Stop('classifier_required')))
        stack.enter_context(patch.object(t,'mj',tape))
        a.go('OBSERVE')
        packet,(b,status) = a.sense(t,r,seed,0)
        assert status=='clear' and check(b,0.)['status']=='continue_checks' and not tape.steps
        before = dict(seed=seed,goal=angle)
        if audit:
            audit(t,r,scene,seed,'before',round(t.m.cam_pos[t.top,1]*1000))
        if refine:
            before["policy"] = "C"
            stack.enter_context(view.shift(t,-float(t.m.cam_pos[t.top,1])))
            packet,_ = view.observe(t,r,seed,0)
        a.observed(bin=b)
        try:
            if refine:
                a.look(a,angle,packet)
            else:
                motion.turn(a,angle,packet)
        except Stop as exc:
            return [dict(before,gate=str(exc),steps=tape.steps,
                         min_mm=(a.search or a.looks)[-1].get('min_mm'))]
        assert not a.s.latched and set(tape.states)=={'LOOK'}
        before.update(steps=tape.steps,gate='clear',min_mm=a.looks[-1]['min_mm'])
        base = float(t.m.cam_pos[t.top,1])
        if audit:
            audit(t,r,scene,seed,'after',base)
            return before
        for dy in range(-180,181,30):
            with view.shift(t,dy/1000-base):
                packet,(other,status) = view.observe(t,r,seed,75)
                assert aligned(packet,dy/1000)
                v = footprint(packet)
                ok = status=='clear' and check(other,a.robot()[0][0])['status']=='continue_checks'
                if ok:
                    ok = np.linalg.norm(other.center-b.center)<=.004
                necessary = (ok and v['count']==2 and not v['orphan']
                        and all(not v[k] for k in ('small_high','large_high','small_edge','large_edge')))
                rows.append(dict(before,dy=dy,status=status,rim=int(ok),necessary=int(necessary),**v))
    return rows


if __name__=='__main__':
    refine = '--single-audit' not in sys.argv
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        records = []
        for item in read(FIRST/'first19.csv'):
            if item['seed'] in ('5943002','5943004'):
                for angle in (-1.4,1.4,-.7,.7,-.35,.35):
                    result = run(args,item,angle,refine)
                    print(item['seed'],angle,result[0]['gate'],result[0]['min_mm'],[x['dy'] for x in result if x.get('necessary')],flush=True)
                    records.extend(result)
                    if refine and result[0]['gate']=='blind_zone':
                        break
        write(OUT/('refined.csv' if refine else 'pan.csv'),records)
