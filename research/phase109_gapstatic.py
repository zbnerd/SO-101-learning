"""Post-placement geometry audit, before any control or time integration."""
from pathlib import Path
import json
import sys
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_shoulder import calibrate
from phase109_firstgate import gap_mm
from phase109_recovery_score import write,save

OUT=ROOT/'results/phase10-clearance-v1'


def static(t,x):
    from phase09_gates_probe import layout,cam
    from phase09_multi_reach import robot_ids
    from phase09_compare import stamp
    scene=layout(x)
    t.configure(x['seed'],False)
    t.place(scene.props(cam.scene.prop))
    m,d=t.m,t.d
    assert d.time==0 and abs(d.qpos[t.qa[0]])<1e-12
    before=stamp(t,scene.shape)
    t.mj.mj_forward(m,d)
    robot=set(robot_ids(m))
    wall=set(np.flatnonzero(m.geom_bodyid==m.body('round_bin').id))
    box,=[g for g in robot if m.geom_bodyid[g]==m.body("shoulder").id and np.allclose(m.geom_aabb[g,3:],[.038,.025,.020])]
    assert len(wall)==33
    contacts=[(int(c.geom1),int(c.geom2),float(c.dist)) for c in d.contact
              if (c.geom1 in robot and c.geom2 in wall) or (c.geom2 in robot and c.geom1 in wall)]
    # Contact manifolds give signed penetration. A zero from a generic
    # distance query for disjoint collision shapes is not a contact.
    signed=min((v for a,b,v in contacts),default=None)
    links=sorted({i for a,b,_ in contacts for i in (a,b) if i in robot})
    lower=gap_mm(d.body('round_bin').xpos[:2],0.,104.503212)
    assert stamp(t,scene.shape)==before and d.time==0
    return dict(seed=x['seed'],scene=x['scene'],initial=before,contacts=len(contacts),
                shoulder_box=box,robot_geom='|'.join(map(str,links)),box_lower_mm=lower,
                min_contact_mm=None if signed is None else signed*1000,commands=0)


if __name__=='__main__':
    part=sys.argv[1]
    assert part in ('dev','test')
    jobs=['gapdev'+k for k in 'abcd'] if part=='dev' else ['gapnewa','gapnewb']
    items=[r for name in jobs for r in json.loads((OUT/(name+'.json')).read_bytes())['items']]
    assert len(items)==len({x['seed'] for x in items})==60
    z,_,_=init(Path(sys.argv[2]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,_,p,_):
        result=calibrate(p,z.h.HOME)
        rows=sorted([static(t,x) for x in items],key=lambda r:r['seed'])
    save(OUT/'fk.json',result)
    write(OUT/(part+'_static.csv'),rows)
    print('initial',part,'contacts',sum(r['contacts'] for r in rows),'min mm',min(r['box_lower_mm'] for r in rows))
