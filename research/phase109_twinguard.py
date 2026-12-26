"""Keep Shield at HOME and recheck the final anchor before PLAN_GRASP on every branch."""
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase109_glimpseshield import Shield,Stop,outside
from phase109_glimpsereview import first
from phase109_shell import certified
from phase109_twincheck import residual


class Guard(Shield):
    packet = None

    def sense(self,t,r,s,frame):
        answer = super().sense(t,r,s,frame)
        if self.c.state=='OBSERVE':
            packet,(b,status) = answer
            if b is not None and status=='clear':
                self.packet = (self.tape.steps,self.robot()[:3],b,packet)
        return answer

    def observed(self,**values):
        if self.c.state=='ESTIMATE_POSE' and 'anchor' in values:
            start = perf_counter()
            if self.packet is None:
                raise Stop('missing_foreground')
            tick,state,b,packet = self.packet
            if (tick!=self.tape.steps or self.first is not b or not certified(b) or
                    not all(np.array_equal(x,y) for x,y in zip(state,self.robot()[:3]))):
                raise Stop('stale_foreground')
            xy = values['anchor'].item.position[:2]
            try:
                result = residual(*outside(packet,b.center),xy)
            except ValueError as e:
                raise Stop(str(e)) from e
            self.record('singleton',block_x=xy[0],block_y=xy[1],shift=packet[0]['top'][1].origin[1],
                        wall_ms=1000*(perf_counter()-start),**result)
            if result['status']!='clear':
                raise Stop(result['status'])
        return super().observed(**values)


def worker(jobs):
    with patch.object(first.post,'Posture',Guard):
        return first.original(jobs)
