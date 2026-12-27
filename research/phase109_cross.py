"""Use calibrated opposing views only to veto. No additional motion authority."""
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch
import numpy as np

from phase109_span import Early,Span,first,Stop,certified
from phase109_spanrays import blocked_pixels
from phase109_spanscreen import screen
from phase109_crossgrid import bound,capture,initial,residual

ORDER = (270,90)


class Check(Early):
    camera_order = ORDER

    def obstruction(self,packet):
        try:
            return blocked_pixels(packet)
        except ValueError as error:
            raise Stop('invalid_front') from error

    def look(self,a,angle,packet):
        # This branch asks for a turn before a bin could be certified.
        pixels = self.obstruction(packet)
        if pixels:
            self.record('cross',blocked=pixels,status='blocked_without_bin',views=0)
            raise Stop('blocked_without_bin')
        return super().look(a,angle,packet)

    def sense(self,t,r,s,frame):
        answer = super().sense(t,r,s,frame)
        if self.c.state!='OBSERVE' or self.tape.steps or self.sim or self.s.latched:
            return answer
        packet,(b,status) = answer
        start = perf_counter()
        pixels = self.obstruction(packet)
        if not pixels:
            self.record('cross',blocked=0,status='open',views=0)
            return answer
        if status!='clear' or not certified(b) or b.uncertainty>.004:
            raise Stop('blocked_without_bin')
        if not self.camera_order:
            self.record('cross',blocked=pixels,status='front_obstruction',views=0)
            raise Stop('front_obstruction')
        before = self.robot()[:3]
        try:
            cells = initial(packet,b.center)
            meta = dict(blocked=pixels,original_cells=len(cells))
            for n,angle in enumerate(self.camera_order,1):
                depth,cam = capture(t,r,s,angle)
                path = self.tape.db.arrays('sensor',f'cross{angle}',depth=depth,
                        calibration=np.r_[cam.origin,cam.rotation.ravel(),cam.fovy])
                self.tape.db.event('event',name='cross_depth',source=path,angle=angle,tick=0)
                cells = residual(cells,(depth,cam))
                result = bound(cells)
                meta.update({f'cells_{angle}':len(cells),f'digest_{angle}':sha256(depth.tobytes()).hexdigest()})
                if result['status']!='unseen_space':
                    break
        except ValueError as error:
            raise Stop('invalid_depth') from error
        self.record('cross',views=n,wall_ms=1000*(perf_counter()-start),**meta,**result)
        if self.tape.steps or any(not np.array_equal(u,v) for u,v in zip(before,self.robot()[:3])):
            raise Stop('stale_foreground')
        if result['status']!='continue_checks':
            raise Stop(result['status'])
        return answer


class Cross(Span,Check):
    """Preserve the prior checks before and after the new observation."""


class Lock(Cross):
    camera_order = ()


def worker(jobs):
    rig = first.post.old.rig

    @contextmanager
    def obstructed():
        with rig() as args,screen(args[0],30,True):
            yield args

    with patch.object(first.post.old,'rig',obstructed),patch.object(first.post,'Posture',Cross):
        return first.original(jobs)
