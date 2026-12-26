"""Stationary crop/entry controls. Camera poses, noise, edge and floor tests remain fixed."""
from types import SimpleNamespace
from dataclasses import replace
import csv
import numpy as np
from phase109_collect import ROOT, init, local_rig


def controls(args):
    from phase109_focus import approach
    from phase109_shell import certified
    from phase09_fsm_task import bins, fb, scan
    from phase09_sight import crop
    from phase09_gates_chain import state
    from phase09_hover import HOME
    t, r, p, _ = args
    scans, entries = [], []
    for j, xy in enumerate(((.11,-.23),(.145,.19),(.15,-.15))):
        seed = 5923100+j
        specs = bins.layout(seed,'round_bin')
        dest = specs[1]
        dest['xy'] = np.array(xy)
        t.configure(seed, False)
        t.place([dest])
        _, (prior, why) = bins.observe(t,r,seed,0)
        assert why=='clear' and certified(prior)
        for i, case in enumerate(('empty','occupied','absent','shifted','occluded')):
            obstacle = dict(specs[0], xy=dest['xy']+[.018,0.])
            updated = dict(dest, xy=dest['xy']+[.032,0.]) if case=='shifted' else dest
            t.configure(seed, False)
            t.place([] if case=='absent' else [updated]+([obstacle] if case=='occupied' else []))
            if case=='occupied':
                t.d.joint('block_free').qpos[2]=.018
            t.mj.mj_forward(t.m,t.d)
            for name, clouds in (('fixed',scan.depths(t,r,seed,i+10)),
                                 ('centered',crop(t,r,seed,i+10,prior.center))):
                if case=='occluded':
                    clouds = [a[a[:,0]<prior.center[0]] for a in clouds]
                info,b = scan.measure(clouds,prior)
                scans.append(dict(seed=seed, case=case, crop=name, free=int(b is not None),
                                  rim=info['rim'], coverage=info.get('coverage'), seen=info.get('seen'),
                                  raised=info.get('raised'), issued=0))
        # Non-actuating, independent calibrated arm preview. Only the positive must pass.
        s = state(p, HOME)
        for case in ('clear','bin_at_shoulder','cube_at_shoulder','mismatch','joint'):
            b = replace(prior, center=np.array([.06,0.])) if case=='bin_at_shoulder' else prior
            dest_xy = b.center+[.02,0.] if case=='mismatch' else b.center
            cube_xy = [.06,0.] if case=='cube_at_shoulder' else [.30,.28]
            cube = SimpleNamespace(class_name='block',position=np.r_[cube_xy,.014],
                                   dimensions=np.full(3,.028),top=np.r_[cube_xy,.028])
            item = SimpleNamespace(class_name='round_bin',position=np.r_[dest_xy,.024])
            u = np.tile(HOME,(8,1))
            if case=='joint':
                u[-1,0] = p.hi[0]+.001
            log = {}
            gate = approach(b,p,s,u,[cube,item],log)
            entries.append(dict(seed=seed,case=case,gate=gate,issued=0,**log))
    return scans, entries


if __name__=='__main__':
    z, _, _ = init(ROOT/'results/local/recovery-sensors', ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        results = controls(args)
    out = ROOT/'results/phase10-recovery-v1'
    out.mkdir(exist_ok=True)
    for name,rows in zip(('crop','entry'),results):
        with (out/(name+'_controls.csv')).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
