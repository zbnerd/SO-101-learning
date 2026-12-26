"""Before accepting a clear primary scan, consult all eight calibrated views.

The extra evidence only vetoes. Keep the original clouds for control, including
the original eight-way recovery on a distance-only failure of both scans.
"""
from time import perf_counter
from unittest.mock import patch
import numpy as np
import phase109_floor as bank


def assess(clouds, prior, ref, extra):
    """Check the existing rim, locked and refitted grids, per-view and pooled vetoes."""
    assert len(clouds)==5 and ref['free']==1 and ref['hole_mm']<=4.5
    if len(extra)!=8 or any(c.ndim!=2 or c.shape[1]!=3 or not len(c) or
                            not np.isfinite(c).all() for c in extra):
        return dict(guard='missing',views=len(extra))
    peak = 0
    compatible = True
    for part in [[c] for c in extra]+[extra]:
        merged = clouds+part
        info,b = bank.scan.measure(merged,prior)
        d,raised,_ = bank.distances(merged,prior,ref)
        peak = max(peak,raised,info.get('raised',0))
        compatible &= bank.valid(info,prior) and raised<=1
    status = ('occupied' if peak>1 else 'conflict' if not compatible else
              'unresolved' if b is None or d.max()>bank.LIMIT else 'clear')
    return dict(guard=status,views=8,peak=peak,pooled=info.get('raised'),
                locked_count=raised,pooled_mm=info.get('hole_mm'),locked_mm=1000*d.max())


def verdict(first,scan):
    """Evaluate both interventions separately. Only their conjunction can pass."""
    history = int(first.get('raised',0)>1)
    return dict(prior_veto=history,allow=int(not history and scan['guard']=='clear'))


def attach(agent,stack):
    from phase109_shell import certified
    original = bank.scan.depths
    first = None

    def depths(t,r,seed,index):
        nonlocal first
        clouds = original(t,r,seed,index)
        if index not in (2,12) or agent.c.state!='VERIFY_FREE_SPACE':
            return clouds
        pl = agent.guard.instance
        if agent.s.latched or pl is None or not certified(pl.bin):
            agent.s.veto('precheck_unavailable')
        b = pl.bin
        info,estimate = bank.scan.measure(clouds,b)
        if index==2:
            first = info
            agent.record('floor_prior',name=b.name,center_x=b.center[0],center_y=b.center[1],
                ox=b.outer[0],oy=b.outer[1],ix=b.inner[0],iy=b.inner[1],yaw=b.yaw,
                height=b.height,floor=b.floor,confidence=b.confidence,uncertainty=b.uncertainty,
                status=b.status,coverage=b.coverage,count=b.count,shift=t.d.cam_xpos[t.top,1])
        if first is None:
            agent.s.veto('precheck_missing_first')
        recovery = (estimate is None and index==12 and bank.only_hole(first,b)
                    and bank.only_hole(info,b))
        if estimate is None and not recovery:
            return clouds
        start = perf_counter()
        tick = agent.tape.steps
        before = tuple(x.copy() for x in agent.robot()[:3])
        extra = bank.capture(t,r,seed,index,b.center)
        if recovery:
            # Original branch already inspected the same eight views. Never resample.
            name,answer,checks,status = bank.choose(clouds,b,info,extra)
            log = dict(guard=status,views=8,action=name,pooled=checks[-1].get('raised'),
                       locked_count=checks[-1]['raised_locked'])
        else:
            log = assess(clouds,b,info,extra)
            answer = clouds
        if tick!=agent.tape.steps or not all(np.array_equal(x,y) for x,y in zip(before,agent.robot()[:3])):
            agent.s.veto('changed_state')
        outcome = verdict(first,log)
        agent.record('precheck',index=index,branch='recovery' if recovery else 'primary',
                     wall_ms=1000*(perf_counter()-start),**log,**outcome)
        if not outcome['allow'] and not recovery:
            agent.s.veto('precheck_history' if outcome['prior_veto'] else 'precheck_'+log['guard'])
        # The unchanged placement controller will measure the chosen clouds again.
        return answer

    stack.enter_context(patch.object(bank.scan,'depths',depths))
