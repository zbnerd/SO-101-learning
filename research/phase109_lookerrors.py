"""For missing stationary fits, run only the original supervised observation prefix, then score."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_observations import OUT,read,write
from phase109_firstgate import check


def prefix(args,item):
    from phase09_compare import Audit,stamp
    from phase09_gates_probe import layout,cam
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
    with TemporaryDirectory() as tmp, patch.object(ledger,'ROOT',Path(tmp)), ExitStack() as stack:
        db = ledger.episode('prefix109',seed,item['scene'],'diagnostic','observe')
        a.tape = tape = ledger.Capture(t,a,db)
        tape.audit = Audit(t,scene.shape)
        a.stack = stack
        # No classifier is available here. Never replace its output, omit the observation instead.
        stack.enter_context(patch.object(cam.servo,'initial',side_effect=Stop('classifier_required')))
        stack.enter_context(patch.object(t,'mj',tape))
        a.go('OBSERVE')
        try:
            _,(b,status) = a.sense(t,r,seed,0)
        except Stop as exc:
            b,status = None,str(exc)
        gate = check(b if status=='clear' else None,a.robot()[0][0])
    assert all(k=='LOOK' for k in tape.states)
    assert a.views[0]['why']==item['reason']
    row = dict(seed=seed,part=item['part'],group=item['group'],initial=item['initial'],
               status=status,steps=tape.steps,views=len(a.views),gate=gate['status'],
               priority=item['status'],veto=a.s.latched,certified=int(gate['status']!='unknown'))
    if row['certified']:
        delta = 1000*(b.center-np.array([float(item['truth_x']),float(item['truth_y'])]))
        radial = 500*max(b.outer)-float(item['truth_r_mm'])
        row.update(x=b.center[0],y=b.center[1],r_mm=500*max(b.outer),coverage=b.coverage,
            dx_mm=delta[0],dy_mm=delta[1],center_mm=np.linalg.norm(delta),radial_mm=radial,
            abs_radial_mm=abs(radial),vs_prior_mm=500*max(b.outer)-105,
            sigma_mm=b.uncertainty*1000,outside_mm=np.linalg.norm(delta)-radial,
            zero_mm=gate['zero_mm'],home_upper_mm=gate['home_upper_mm'])
    return row


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    todo = [r for r in read(OUT/'observations.csv') if r['certified']=='0']
    with local_rig(z,False) as args:
        result = []
        for i,item in enumerate(todo):
            x = prefix(args,item)
            result.append(x)
            print(i+1,x['seed'],x['status'],x['steps'],x['gate'],flush=True)
        write(OUT/'look.csv',result)
