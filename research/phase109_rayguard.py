"""Additional stationary veto. No labels, object poses or replay state."""
from time import perf_counter
from unittest.mock import patch
import numpy as np
import phase109_floor as bank
import phase109_precheck as pre

HIGH = (384,512)


def check(primary, prior, aux):
    """Apply the original dual-grid checks also to a second, independent bank."""
    ref,ok = bank.scan.measure(primary,prior)
    if len(aux)!=8 or any(c.ndim!=2 or c.shape[1]!=3 or not len(c)
                         or not np.isfinite(c).all() for c in aux):
        return dict(guard='missing')
    if ok is not None:
        return pre.assess(primary,prior,ref,aux)
    if not bank.only_hole(ref,prior):
        return dict(guard='conflict')
    _,_,rows,status = bank.choose(primary,prior,ref,aux)
    all_views = rows[-1]
    peak = max(max(x['raised_locked'],x.get('raised',0)) for x in rows[1:])
    # Require pooled coverage even if an individual recovery view was sufficient.
    if status=='clear' and not all_views['eligible']:
        status = 'unresolved'
    return dict(guard='occupied' if peak>=2 else status,views=8,peak=peak,
                pooled=all_views.get('raised'),locked_count=all_views['raised_locked'],
                pooled_mm=all_views.get('hole_mm'),locked_mm=all_views['locked_mm'])


def second(t,r,seed,index,prior):
    return bank.capture(t,r,seed,index+100,prior.center)


def attach(agent,stack):
    # Install outside the original f4baa77 guard. A rejection is final.
    original = bank.scan.depths

    def depths(t,r,seed,index):
        clouds = original(t,r,seed,index)
        if index not in (2,12) or agent.c.state!='VERIFY_FREE_SPACE':
            return clouds
        b = agent.guard.instance.bin
        _,approved = bank.scan.measure(clouds,b)
        if approved is None:
            return clouds
        if agent.s.latched or len(clouds)<5:
            agent.s.veto('ray_invalid')
        tick = agent.tape.steps
        before = tuple(x.copy() for x in agent.robot()[:3])
        tic = perf_counter()
        with t.mj.Renderer(t.m,height=HIGH[0],width=HIGH[1]) as high:
            ready = perf_counter()
            extra = second(t,high,seed,index,b)
            result = check(clouds[:5],b,extra)
            done = perf_counter()
        if tick!=agent.tape.steps or not all(np.array_equal(x,y) for x,y in zip(before,agent.robot()[:3])):
            agent.s.veto('changed_state')
        agent.record('ray_guard',index=index,wall_ms=1000*(perf_counter()-tic),
                     scan_ms=1000*(done-ready),**result)
        if result['guard']!='clear':
            agent.s.veto('ray_'+result['guard'])
        return clouds
    stack.enter_context(patch.object(bank.scan,'depths',depths))
