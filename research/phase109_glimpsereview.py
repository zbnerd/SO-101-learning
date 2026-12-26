"""Route the original 14 mm review through its native single-camera reader.

In OBSERVE, bins.observe normally starts HOME fusion. During Integrated.review the
camera is deliberately displaced in X or Y. Verify that displacement explicitly.
"""
from unittest.mock import patch
import numpy as np
from phase109_glimpse import Glimpse,first,cam,bins,view,Stop,VETO


def calibrated(packet,base):
    z,c = packet[0]['top']
    allowed = np.array([[0.,-.014,0.],[-.014,0.,0.]])+[.13,base,.87]
    return (np.isfinite(z).all() and np.min(np.linalg.norm(allowed-c.origin,axis=1))<.001
            and abs(c.fovy-48)<1e-5 and abs(c.rotation[2,2]-1)<1e-6)


class Reviewed(Glimpse):
    def review(self,t,r,model,s,b,items):
        if (self.c.state!='OBSERVE' or not any(
                o.class_name=='block' and o.status=='uncertain' for o in items)):
            return super().review(t,r,model,s,b,items)
        base = float(t.m.cam_pos[t.top,1])

        def read(*args):
            packet,(other,status) = view.observe(*args)
            self.record('native_review',shift=t.m.cam_pos[t.top,1],x=t.m.cam_pos[t.top,0],status=status)
            if not calibrated(packet,base) or status in VETO:
                raise Stop('calibration_or_conflict')
            return packet,(other,status)

        # SELECT_TARGET normally reads exactly this one packet in the original review.
        with patch.object(bins,'observe',read):
            return super().review(t,r,model,s,b,items)


def worker(jobs):
    with patch.object(first.post,'Posture',Reviewed):
        return first.original(jobs)
