"""Scoring-only counterfactual: remove the robot in one auxiliary renderer, with all original depths fixed."""
from pathlib import Path
import sys
import numpy as np
from phase109_crossaudit import OUT,ROOT,prior,singles,screen
from phase109_crossgrid import capture,residual,bound,initial


def study(args):
    from phase09_gates_probe import layout,cam,hide_robot
    from phase09_gates_control import view
    t,r,_,_ = args
    table = {x['seed']:x for x in prior.read(OUT/'single.csv')}
    rows = []
    with screen(t,30,True):
        for item in singles():
            seed = item['seed']
            row = table[str(seed)]
            if row['gate']!='continue_checks':
                continue
            t.configure(seed,False)
            t.place(layout(item).props(cam.scene.prop))
            before = t.d.qpos.copy()
            first = prior.stationary(t,r,seed)
            packet,(b,status) = view.acquire(t,r,seed,0,view.SETS['TSS'])[first['selected']][:2]
            cells = initial(packet,[first['x'],first['y']])
            assert first['certified'] and status=='clear' and len(cells)==int(row['base_cells'])
            result = dict(seed=seed,sigma_mm=first['sigma_mm'],gate_sigma=int(first['sigma_mm']<=4))
            with hide_robot(t):
                for angle in (180,90,270):
                    a = 'a'+str(angle)
                    rem = residual(cells,capture(t,r,seed,angle))
                    result.update({a+'_cells':len(rem),a+'_status':bound(rem)['status']})
                    assert len(rem)<=int(row[a+'_cells'])
            assert t.d.time==0 and np.array_equal(t.d.qpos,before)
            rows.append(result)
    prior.write(OUT/'shadow.csv',rows)


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        study(args)
