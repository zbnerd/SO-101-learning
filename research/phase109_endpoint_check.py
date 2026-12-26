"""Check the fixed HOME goal before carry. Truth audit runs last on a separate copy."""
from copy import copy
from itertools import product
from pathlib import Path
import csv
import numpy as np
from phase109_collect import ROOT, init, local_rig


def preflight(pl, q):
    """Return a necessary condition only, never an authorization."""
    from phase109_shell import ShortReturn
    from phase09_gates_chain import state
    check = ShortReturn(pl, pl.bin, state(pl.p, q))
    return check.clearance(q)


def contacts(t, ids, case, samples):
    # This channel cannot create or approve commands. No simulation steps.
    d = copy(t.d)
    wall = t.m.geom('panel_'+case).id if case != 'clear' else -1
    out = []
    for q in samples:
        d.qpos[t.qa] = q
        t.mj.mj_forward(t.m, d)
        hits = [float(c.dist) for c in d.contact
                if (c.geom1 == wall and c.geom2 in ids) or (c.geom2 == wall and c.geom1 in ids)]
        out.append(min(hits, default=0.))
    return np.asarray(out)


def assess(args):
    import phase109_paths as path
    from phase09_hover import HOME
    from phase09_gates_chain import state
    from phase109_shell import ShortReturn
    a, res = path.prefix(args, 5911000)
    model = path.template(args[0].mj)
    grid = HOME + np.array(list(product([-.01, 0., .01], repeat=6)))
    result = []
    for case in ('clear', 'inner', 'sealed'):
        seed = 5911100+list(path.CASES).index(case)
        t = path.fork(a, model, case, seed)
        with t.mj.Renderer(t.m,height=192,width=256) as r:
            packet, (b, why) = path.bins.observe(t,r,seed,410)
            assert path.bins.consistent(a.first,b) and path.hidden_rays(packet,b)==0
        pl = path.MultiStart(a.p, path.fb.Robot.read(t), res[-1], res[-2], b, path.reading(case))
        fixed = preflight(pl, HOME)
        check = ShortReturn(pl, b, state(pl.p, HOME))
        margins = np.array([check.clearance(q) for q in grid])
        assert abs(fixed - margins[len(grid)//2]) < 1e-10
        status = 'continue_checks' if fixed > 0 else 'home_goal_blocked'
        # Only after the decision. Keep measured and labelled results distinct.
        physical = contacts(t, set(pl.robot), case, grid)
        row = dict(case=case,seed=seed,status=status,issued=0,home_mm=fixed*1000,
                   sampled=len(grid), safe_samples=int(sum(margins>0)),
                   best_mm=1000*max(margins), contacts=int(sum(physical<0)),
                   home_contact_mm=1000*physical[len(grid)//2])
        print(row,flush=True)
        result.append(row)
    return result


if __name__=='__main__':
    z, _, _ = init(ROOT/'results/local/recovery-endpoint', ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        result = assess(args)
    out = ROOT/'results/phase10-recovery-v1'
    out.mkdir(exist_ok=True)
    with (out/'endpoints.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
