"""Check the intervention against actual MuJoCo geometry. No robot commands or rollouts."""
import sys
from pathlib import Path
from types import SimpleNamespace
import shutil
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import save


def audit(p):
    import phase109_gaprun as run
    import phase109_shell as shell
    from phase109_firstgate import check,gap_mm
    from phase09_multi_reach import robot_ids
    from phase09_place_motion import points_for
    g=run.BOX
    ids=robot_ids(p.m)
    planner=SimpleNamespace(p=p,robot=ids,bounds=p.m.geom_aabb[ids],round_shell=True,pad_margin=.014)
    i=run.registered(planner)
    assert ids[i]==g
    b=SimpleNamespace(name='round_bin',outer=np.array([.209,.209]),height=.048,coverage=1.,
                      count=100,confidence=1.,status='clear',uncertainty=.004,floor=.004,yaw=0.)
    rng=np.random.default_rng(621)
    verify=[]
    passes=0
    changed=0
    original=shell.bounds
    for pan in np.linspace(-1.5,1.5,101):
        p.d.qpos[p.qa]=rng.uniform(p.lo,p.hi)
        p.d.qpos[p.qa[0]]=pan
        p.mj.mj_fwdPosition(p.m,p.d)
        R=p.d.geom_xmat[ids].reshape(-1,3,3)
        c=p.d.geom_xpos[ids]+np.einsum('ijk,ik->ij',R,planner.bounds[:,:3])
        e=np.einsum('ijk,ik->ij',np.abs(R),planner.bounds[:,3:])
        payload=np.full(3,.014)
        shoulder=p.d.geom_xpos[g]+points_for(p,g)@p.d.geom_xmat[g].reshape(3,3).T
        for radius in (.115,.126,.138):
            b.center=np.array([.0388353,0])+np.array([np.cos(pan),-np.sin(pan)])*(radius+.05)
            xyz=np.array([[*b.center,.025],[.4,.2,.01]])
            sizes=np.array([[.117,.117,.025],[.04,.03,.01]])
            locations=np.vstack([c,[.2,.16,.07]])
            extents=np.vstack([e,payload])
            frozen=original(planner,locations,extents,xyz,sizes,.014)
            before=check(b,pan)
            old=shell.RoundEnvelope.link_clear(planner,shoulder,b,.012)
            with run.allowance(3):
                after=check(b,pan)
                candidate=shell.bounds(planner,locations,extents,xyz,sizes,.014)
                new=shell.RoundEnvelope.link_clear(planner,shoulder,b,.012)
                planner.round_shell=False
                inactive=shell.bounds(planner,locations,extents,xyz,sizes,.014)
                planner.round_shell=True
            assert np.array_equal(inactive,frozen) and shell.bounds is original
            assert before['required_mm']==131 and after['required_mm']==122
            assert (candidate[i,0]>.014)==(new is True)==(radius>.122)
            assert (frozen[i,0]>.014)==(old is True)==(radius>.131)
            assert (gap_mm(b.center,pan,122)>0)==(radius>.122)
            diff=candidate-frozen
            verify.append(abs(diff[i,0]-.009))
            diff[i,0]=0
            assert not diff.any()
            changed+=int(new and not old)
            passes+=1
    assert max(verify)<1e-12 and changed==101
    return dict(samples=passes,other_changed=0,admission_changes=changed,
                max_delta_residual_mm=max(verify)*1000,commands=0)


if __name__=='__main__':
    work=Path(sys.argv[1]).resolve()
    z,_,_=init(work,ROOT/'.venv/so101-assets')
    shutil.copyfile(ROOT/'results/phase10-posture-v1/protocol.json',work/'posture.json')
    with local_rig(z,False) as (_,_,p,_):
        result=audit(p)
    save(ROOT/'results/phase10-clearance-v1/scope.json',result)
    print(result)
