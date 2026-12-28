"""Simulation-only information intervention. Never import this into an operational controller."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

from phase109_span import Span,first
from phase09_fsm_task import bins,cam,Stop
from phase09_scene_view import Observation,cat
from phase09_prepose import Instance
from phase09_objects import BIN_RADIUS, HEIGHT, HALF

post=first.post
SIDE=2*HALF[1,0]
# The input to the unchanged contact solver is a point set, not a pose.
AXIS=np.linspace(-SIDE/2,SIDE/2,9)
SURFACE=np.array([[x,y,SIDE/2] for x in AXIS for y in AXIS])


def block(t,stamp):
    body=t.d.body('block')
    rot=body.xmat.reshape(3,3)
    xyz=body.xpos+SURFACE@rot.T
    point=xyz.mean(axis=0)
    angle=np.arctan2(rot[1,0],rot[0,0])
    # No synthetic camera mask. Class/identity, shape and pose are given by the Oracle.
    obj=Observation(0,cat.NAMES.index('block'),'block',1.,[],None,body.xpos.copy(),
                    point,np.full(3,SIDE),angle,4.,'non_target','visible',None,confirmed=True)
    return Instance(obj,xyz,stamp,'PRESENT',np.asarray([.96,.30,.11]))


def destination(t,width):
    # Only for the predeclared, empty, single-object round-bin fixture. Analytic
    # full rim and floor support are Oracle data, not measured camera coverage.
    center=t.d.body('round_bin').xpos[:2].copy()
    xy=t.d.body('block').xpos[:2]
    radius=width/np.sqrt(2)+.010
    if np.linalg.norm(center-xy)<=BIN_RADIUS+np.sqrt(3)*SIDE/2 or radius>=BIN_RADIUS:
        return None,'occupied'
    side=t.m.geom('bin_side_0').size
    outer=2*np.hypot(BIN_RADIUS+2*side[0],side[1])
    floor=2*t.m.geom('bin_floor').size[1]
    a=np.arange(-radius,radius,.004)
    count=np.count_nonzero(np.hypot(a[:,None],a)<radius)
    return bins.Bin('round_bin',center,np.full(2,outer),np.full(2,2*BIN_RADIUS),0.,
                    HEIGHT,floor,1.,.004,'clear',1.,int(count)),'clear'


class Truth(Span):
    def hooks(self,stack):
        super().hooks(stack)
        original=bins.destination
        observe=cam.servo.watch.sample
        frontal=cam.frontal

        def rim(packet,width=.032):
            b,status=original(packet,width)
            if self.c.state not in ('OBSERVE','PLAN_APPROACH','VERIFY_DESTINATION'):
                return b,status
            truth,why=destination(self.t,width)
            self.record('oracle_bin',native_status=status,status=why,
                        center_x=truth.center[0] if truth else None,
                        center_y=truth.center[1] if truth else None)
            return truth,why

        def sample(t,r,model,seed,frame):
            if self.c.state not in ('OBSERVE','SELECT_TARGET','PLAN_APPROACH'):
                return observe(t,r,model,seed,frame)
            if model is None:  # Offline geometry smoke check, no classifier loaded.
                data,refs=t.snapshot(r,seed,frame)
                elapsed=0.
            else:
                _,_,data,refs,elapsed=observe(t,r,model,seed,frame)
            cube=block(t,frame/30)
            b,status=destination(t,.032)
            if b is None:
                raise Stop('oracle_'+status)
            at=np.r_[b.center,b.height/2]
            obj=Observation(1,cat.NAMES.index(b.name),b.name,1.,[],None,at,
                np.r_[b.center,b.height],np.r_[b.outer,b.height],0.,4.,
                'destination','visible',None,confirmed=True)
            other=Instance(obj,np.empty((0,3)),frame/30,'PRESENT',np.zeros(3))
            self.record('oracle_objects',frame=frame,block_x=cube.item.position[0],
                        block_y=cube.item.position[1],center_x=b.center[0],center_y=b.center[1])
            return [cube,other],0,data,refs,elapsed

        def refresh(t,r,anchor,src,packet,frame):
            measured,why=frontal(t,r,anchor,src,packet,frame)
            if self.c.state!='REOBSERVE':
                return measured,why
            current=block(t,frame/30)
            self.record('oracle_refresh',native_status=why,frame=frame,
                        block_x=current.item.position[0],block_y=current.item.position[1])
            return current,'oracle'

        for owner,name,fn in ((bins,'destination',rim),(cam.servo.watch,'sample',sample),(cam,'frontal',refresh)):
            stack.enter_context(patch.object(owner,name,fn))


def worker(jobs):
    with patch.object(post,'Posture',Truth):
        return first.original(jobs)


def run():
    post.torch.set_num_threads(1)
    cfg=json.loads(Path('fixtures.json').read_bytes())
    items=cfg['items']
    assert len(items)==30 and all(x['group']=='both' and x['split']=='diagnostic'
                                 and not x['seed']%2 for x in items)
    mode=post.SPEC['paired'][0]
    jobs=[(x,dict(initial=x['initial'],track=f"both_{x['seed']}_pilot",scene=x['scene']),mode)
          for x in items]
    post.mounts()
    h=post.old.ledger.filehash
    post.save('setup.json',dict(job=cfg['job'],fixtures=h(Path('fixtures.json')),
        python=post.platform.python_version(),torch=str(post.torch.__version__),
        numpy=np.__version__,scipy=post.scipy.__version__,mujoco='3.3.7',hz=30,substeps=20,deadline=30,
        source={f.name:h(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    for name in rows[0]:
        post.table(name+'.csv',[v for row in rows for v in row[name]])


if __name__=='__main__':
    run()
