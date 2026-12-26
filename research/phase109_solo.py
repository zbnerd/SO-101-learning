"""One physically fixed camera, with the original depth, rim and free-space tests."""
from time import perf_counter
from unittest.mock import patch

import numpy as np
import phase109_floor as bank


def capture_one(t,r,seed,index,center):
    # Same optics and independent camera-5 noise as the first +Y view. No mirror.
    pose = bank.pose
    with patch.object(bank,'ANGLES',(90,)), patch.object(bank,'pose',lambda angle,side:pose(90,1)):
        cloud, = bank.capture(t,r,seed,index,center)
    return cloud


def decide(clouds,prior,ref,cloud):
    """May add exactly one measured cloud, never drop an original point."""
    assert bank.only_hole(ref,prior) and len(clouds)==5
    combined = clouds+[cloud]
    info,b = bank.scan.measure(combined,prior)
    d,raised,n = bank.distances(combined,prior,ref)
    compatible = bank.valid(info,prior) and raised<=1
    accepted = compatible and b is not None and d.max()<=bank.LIMIT
    status = 'clear' if accepted else 'unresolved' if compatible else 'conflict'
    row = dict(status=status,used=int(accepted),raised_locked=raised,points=n,
               **bank.summary(d),**info)
    return (combined if accepted else clouds),row


def attach(agent,stack):
    from phase109_shell import certified
    original = bank.scan.depths
    first_miss = False

    def depths(t,r,seed,index):
        nonlocal first_miss
        clouds = original(t,r,seed,index)
        if index not in (2,12) or agent.c.state!='VERIFY_FREE_SPACE':
            return clouds
        pl = agent.guard.instance
        if pl is None or not certified(pl.bin) or agent.s.latched:
            return clouds
        prior = pl.bin
        info,b = bank.scan.measure(clouds,prior)
        if index==2:
            # Only the sensed prior and calibration. No simulator labels or scene types.
            agent.record('floor_prior',name=prior.name,center_x=prior.center[0],center_y=prior.center[1],
                ox=prior.outer[0],oy=prior.outer[1],ix=prior.inner[0],iy=prior.inner[1],yaw=prior.yaw,
                height=prior.height,floor=prior.floor,confidence=prior.confidence,uncertainty=prior.uncertainty,
                status=prior.status,coverage=prior.coverage,count=prior.count,shift=t.d.cam_xpos[t.top,1])
            first_miss = b is None and bank.only_hole(info,prior)
            return clouds
        if not first_miss or b is not None or not bank.only_hole(info,prior):
            return clouds
        start = perf_counter()
        before = tuple(x.copy() for x in agent.robot()[:3])
        tick = agent.tape.steps
        cloud = capture_one(t,r,seed,index,prior.center)
        answer,row = decide(clouds,prior,info,cloud)
        if tick!=agent.tape.steps or not all(np.array_equal(x,y) for x,y in zip(before,agent.robot()[:3])):
            agent.s.veto('changed_state')
        agent.record('solo',index=index,camera=90,side=1,wall_ms=1000*(perf_counter()-start),**row)
        return answer

    stack.enter_context(patch.object(bank.scan,'depths',depths))
