"""Pre-LOOK veto at the first certified HOME bin, after the unchanged shoulder veto."""
from time import perf_counter
from unittest.mock import patch

from phase109_twinguard import Guard,first,outside,Stop,certified
from phase109_diameter import decision


class Early(first.First):
    def sense(self,t,r,s,frame):
        answer = super().sense(t,r,s,frame)
        packet,(b,status) = answer
        if (self.c.state!='OBSERVE' or self.tape.steps or self.sim or self.s.latched
                or status!='clear' or b is None or not certified(b)):
            return answer
        start = perf_counter()
        try:
            result = decision(*outside(packet,b.center))
        except ValueError as exc:
            raise Stop('invalid_depth') from exc
        self.record('diameter',frame=frame,shift=packet[0]['top'][1].origin[1],
                    wall_ms=1000*(perf_counter()-start),**result)
        if result['status']=='wide_foreground':
            raise Stop('wide_foreground')
        return answer


class Span(Guard,Early):
    """Joint and Glimpse receive control only after Early returns the original packet."""


def worker(jobs):
    with patch.object(first.post,'Posture',Span):
        return first.original(jobs)
