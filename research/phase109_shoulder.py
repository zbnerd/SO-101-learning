"""Post-hoc shoulder certificate. This module is never imported by a policy."""
from pathlib import Path
from copy import copy
import json
import sys
import numpy as np

from phase109_collect import ROOT, init, local_rig, digest

OUT = ROOT/'results/phase10-posture-v1'
HALF = np.array([.038,.025,.020])
PIVOT = np.array([.0388353,0.,.0624])
BOUNDS = np.array([[0.,-.020],[.050,.020]])
SPEED = np.linalg.norm(BOUNDS[1])*1000  # mm per radian, maximum speed of any box point


def clearance(pan, x, y, radius_mm, pad_mm):
    """Exact mm to a filled cylinder, less padding. Requires vertical overlap."""
    c,s = np.cos(pan),np.sin(pan)
    u,v = x-PIVOT[0],y-PIVOT[1]
    d = np.stack([c*u-s*v,s*u+c*v],axis=-1)
    rho = np.linalg.norm(d-np.clip(d,*BOUNDS),axis=-1)
    return np.maximum(0.,1000*rho-radius_mm)-pad_mm


def bound(x,y,radius_mm,pad_mm):
    grid = np.linspace(-.01,.01,201)
    slack = clearance(grid,x,y,radius_mm,pad_mm)
    # A nearest grid point lies <= 0.00005 rad away. Bound the continuous maximum.
    return dict(zero_mm=slack[100],sample_max_mm=slack.max(),
                home_upper_mm=slack.max()+SPEED*.00005+1e-9)


def calibrate(p, home):
    """Cross-check analytic box against FK with independent arm/wrist variation."""
    m,d = p.m,p.d
    g = 9
    body = m.body('shoulder').id
    assert m.geom_bodyid[g]==body and m.geom_type[g]==int(p.mj.mjtGeom.mjGEOM_BOX)
    assert m.geom_contype[g] or m.geom_conaffinity[g]
    assert np.allclose(m.geom_aabb[g],np.r_[np.zeros(3),HALF],rtol=0,atol=1e-12)
    assert m.body_jntnum[body]==1 and m.joint('shoulder_pan').id==m.body_jntadr[body]
    assert home[0]==0 and np.max(np.abs(p.lo[:1]))<np.pi and p.hi[0]<np.pi
    rng = np.random.default_rng(594)
    errors = []
    for pan in np.linspace(p.lo[0],p.hi[0],401):
        q = rng.uniform(p.lo,p.hi)
        q[0] = pan
        d.qpos[p.qa] = q
        p.mj.mj_fwdPosition(m,d)
        assert np.allclose(d.xpos[body],PIVOT,rtol=0,atol=1e-12)
        for x,y in rng.uniform([.17,-.12],[.25,.12],(3,2)):
            # An interior height of the common vertical slab. Compute in MuJoCo's box axes.
            delta = np.r_[x,y,.0375]-d.geom_xpos[g]
            local = delta@d.geom_xmat[g].reshape(3,3)
            distance = np.linalg.norm(local-np.clip(local,-HALF,HALF))
            actual = max(0,1000*distance-117)-14
            errors.append(abs(actual-clearance(pan,x,y,117,14)))
    assert max(errors)<1e-9
    return dict(mujoco=p.mj.__version__,geom=g,link='shoulder',pivot_m=PIVOT.tolist(),
                half_m=HALF.tolist(),pan_limits=[p.lo[0],p.hi[0]],home_pan=home[0],
                max_speed_mm_per_rad=SPEED,samples=len(errors),max_error_mm=max(errors),
                scene_sha=digest(ROOT/'results/phase09-scene-check-v1/scene_check.json'))


def physical(t,home):
    """Label-only control on copies. Bound distances to all physical bin parts without issuing motion."""
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    from phase109_recovery_score import read,write,OUT as prior
    blocked = json.loads((OUT/'protocol.json').read_bytes())['blocked']
    rows = []
    for r in read(prior/'settle/trials.csv'):
        seed = int(r['seed'])
        if seed not in blocked:
            continue
        scene = layout(r)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        assert stamp(t,scene.shape)==r['initial']
        m,d = t.m,copy(t.d)
        ids = np.flatnonzero((m.geom_bodyid==m.body('shoulder').id) &
                             ((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
        walls = np.flatnonzero(m.geom_bodyid==m.body('round_bin').id)
        assert len(ids)==2 and len(walls)==33
        # Every wall corner and the full floor fit in this disk. Ignore Z for a lower bound.
        center = d.body(scene.shape).xpos[:2]
        corners = np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
        radius = 0.
        for j in walls:
            if m.geom_type[j]==t.mj.mjtGeom.mjGEOM_CYLINDER:
                radius = max(radius,m.geom_size[j,0]+np.linalg.norm(d.geom_xpos[j,:2]-center))
                assert abs(d.geom_xmat[j,8])>.999999999
            else:
                assert m.geom_type[j]==t.mj.mjtGeom.mjGEOM_BOX and abs(d.geom_xmat[j,8])>.999999999
                v = (corners*m.geom_size[j,:2])@d.geom_xmat[j].reshape(3,3)[:2,:2].T
                radius = max(radius,np.linalg.norm(v+d.geom_xpos[j,:2]-center,axis=1).max())
        assert .104<=radius<=.105
        for pan in np.linspace(-.01,.01,201):
            d.qpos[t.qa] = home
            d.qpos[t.qa[0]] = pan
            t.mj.mj_forward(m,d)
            gaps = []
            for i in ids:
                assert m.geom_type[i]==t.mj.mjtGeom.mjGEOM_BOX
                rotation = d.geom_xmat[i].reshape(3,3)
                # Each shoulder box has exactly one vertical local axis.
                assert np.max(abs(rotation[2]))>1-1e-12
                delta = center-d.geom_xpos[i,:2]
                local = delta@rotation[:2,:]
                half = m.geom_size[i]
                gap = np.linalg.norm(local-np.clip(local,-half,half))-radius
                gaps.append((gap,i))
            dist,g = min(gaps)
            contacts = sum((c.geom1 in ids and c.geom2 in walls) or
                           (c.geom2 in ids and c.geom1 in walls) for c in d.contact)
            rows.append(dict(seed=seed,pan=pan,shoulder_geom=g,bin_radius_mm=radius*1000,
                             lower_mm=1000*dist,contacts=contacts,issued=0))
        assert stamp(t,scene.shape)==r['initial']
        print(seed,'static shoulder mm',min(x['lower_mm'] for x in rows if x['seed']==seed))
    assert len(rows)==402
    write(OUT/'physical.csv',rows)


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,_,p,_):
        result = calibrate(p,z.h.HOME)
        physical(t,z.h.HOME)
    print(result)
    (OUT/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
