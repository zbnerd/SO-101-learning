"""Isolated MuJoCo-only fixed shoulder allowance experiment with the existing Span policy."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import phase109_firstgate as firstgate
import phase109_shell as shell
import phase109_focus as focus
from phase109_span import worker as span_worker, first
from phase109_metrology import tracking
from phase09_place_motion import points_for
from phase09_multi_reach import robot_ids

post=first.post
BOX=9
HALF=np.array([.038,.025,.020])


def registered(pl):
    m=pl.p.m
    idx=np.flatnonzero(pl.robot==BOX)
    assert len(idx)==1 and m.geom_bodyid[BOX]==m.body('shoulder').id
    assert int(m.geom_type[BOX])==int(pl.p.mj.mjtGeom.mjGEOM_BOX)
    assert np.allclose(m.geom_aabb[BOX],np.r_[np.zeros(3),HALF],rtol=0,atol=1e-12)
    return idx[0]


@contextmanager
def allowance(extra_mm):
    # The former radial allowance was 12 mm. Link, payload and live uncertainty
    # pads are untouched. No effect on other links, other obstacles or unknown rims.
    assert 0<extra_mm<12
    delta=(12-extra_mm)/1000
    base=shell.bounds
    first_eval=firstgate.evaluate
    link=shell.RoundEnvelope.link_clear
    approach=focus.approach

    def early(center,pan,radius_mm,pad_mm):
        return first_eval(center,pan,radius_mm-1000*delta,pad_mm)

    def bound(pl,c,e,xyz,sizes,pad):
        dist=base(pl,c,e,xyz,sizes,pad)
        if pl.round_shell:
            idx=getattr(pl,'registered_idx',None)
            if idx is None:
                pl.registered_idx=idx=registered(pl)
            # Same separating-plane lower bound with a smaller cylinder. The
            # distance to the original enclosing AABB is conservative as well.
            dist[idx,0]+=delta
        return dist

    def descent(pl,pts,b,margin):
        if link(pl,pts,b,margin):
            return True
        if not pl.round_shell or not shell.certified(b) or pts.shape!=(8,3):
            return False
        registered(pl)
        d=pl.p.d
        shoulder=d.geom_xpos[BOX]+points_for(pl.p,BOX)@d.geom_xmat[BOX].reshape(3,3).T
        if not np.array_equal(pts,shoulder):
            return False
        radius,_=shell.shape(b)
        sep=((pts[:,:2]-b.center)@shell.NORMALS[:,:2].T).min(axis=0).max()-(radius-delta)
        return bool(sep>max(margin,pl.pad_margin,.010+b.uncertainty))

    def entry(b,p,s,u,objects,log):
        # Original approach uses a distinct 4 mm pad instead of 10 mm. Target
        # the SAME final shoulder clearance, including the 6 mm difference.
        ids=robot_ids(p.m)
        assert ids[np.all(p.m.geom_aabb[ids,3:]==HALF,axis=1)].tolist()==[BOX]
        projection=focus.projection

        def scoped(diff,rot,half,radius):
            distance=projection(diff,rot,half,radius)
            shoulder=np.all(half==HALF,axis=1)
            distance[shoulder]+=delta-.006
            return distance
        with patch.object(focus,'projection',scoped):
            return approach(b,p,s,u,objects,log)

    with ExitStack() as stack:
        for module,key,fn in [(firstgate,'evaluate',early),(shell,'bounds',bound),
                              (shell.RoundEnvelope,'link_clear',descent),(focus,'approach',entry)]:
            stack.enter_context(patch.object(module,key,fn))
        yield


def audit(tape,row):
    # Read true poses and actual contacts only after controller termination.
    t=tape.t
    q=np.array(tape.phys['q'])
    ctrl=np.asarray(tape.actions).reshape(-1,6)
    v=np.array(tape.phys['v'])
    a=tracking(dict(ctrl=ctrl,q=q,v=v))
    assert len(q)==len(ctrl)==row['steps']
    p=np.r_[0.,q[:,0]] if len(q) else np.zeros(1)
    center=np.array([row['dest_x'],row['dest_y']],float)
    clearance=firstgate.gap_mm(center,p,104.503212)
    hits=np.asarray(tape.contacts).reshape(-1,10)[:,1:3].astype(int)
    robot=np.isin(hits,robot_ids(t.m))
    wall=t.m.geom_bodyid[hits]==t.m.body('round_bin').id
    contacts=int(np.count_nonzero(robot.any(axis=1)&wall.any(axis=1)))
    return dict(seed=row['seed'],robot_bin_contacts=contacts,box_wall_lower_mm=clearance.min(),
                min_pan=p.min(),max_pan=p.max(),**a)


def worker(args):
    jobs,config=args
    original=post.old.ledger.Capture.export
    seen={}

    def export(tape,row,ev,**kw):
        result=original(tape,row,ev,**kw)
        seen[int(row['seed'])]=audit(tape,row)
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(post.old.ledger.Capture,'export',export))
        if config['policy']=='candidate':
            stack.enter_context(allowance(config['extra_mm']))
        else:
            assert config['policy']=='baseline'
        rows=span_worker(jobs)
    for row in rows:
        trial,=row['trials']
        row['audit']=[seen.pop(int(trial['seed']))]
    assert not seen
    return rows


def run():
    post.torch.set_num_threads(1)
    cfg=json.loads(Path('fixtures.json').read_bytes())
    items=cfg['items']
    assert len(items)==len({r['scene'] for r in items}) and all(
        x['group']=='both' and x['split']=='diagnostic' and not x['seed']%2 for x in items)
    mode=post.SPEC['paired'][0]
    jobs=[(x,None,mode) for x in items]
    post.mounts()
    h=post.old.ledger.filehash
    post.save('setup.json',dict(job=cfg['job'],fixtures=h(Path('fixtures.json')),
        python=post.platform.python_version(),torch=str(post.torch.__version__),
        numpy=np.__version__,scipy=post.scipy.__version__,mujoco='3.3.7',hz=30,substeps=20,deadline=30,
        source={f.name:h(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(worker,[(jobs[i::3],cfg) for i in range(3)]),[])
    for name in rows[0]:
        post.table(name+'.csv',[v for row in rows for v in row[name]])


if __name__=='__main__':
    run()
