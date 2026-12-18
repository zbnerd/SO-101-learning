"""Open-loop separation followed by the original pitched ascent. No outcome labels."""
from time import perf_counter
import numpy as np
from phase09_place import Planner,bins
from phase09_withdraw_motion import path, estimate, fb, motion
from phase09_withdraw_sweep import sweep, safe


class Guard:
    def __init__(self,compare=False):
        self.compare=compare

    def exit(self,t,r,pl,b,original,record):
        tic=perf_counter()
        state=fb.Robot.read(t)
        profile={"benchmark":1} if getattr(self,"benchmark",False) else {}
        scene=estimate(t,r,pl,b,record["seed"],profile)
        profile["cloud_ms"]=1000*(perf_counter()-tic)-profile["camera_ms"]
        record.update(exit_pixels=scene["pixels"],offset_x=scene["offset"][0],
                      offset_y=scene["offset"][1],confidence=int(scene["valid"]))
        if not scene["valid"]:
            return None,"views"
        if self.compare:
            for key,value in sweep(pl,b,state,original,scene).items():
                record["old_"+key]=value
        start=perf_counter()
        u,reason=path(pl.p,state,"D",scene,original,profile)
        profile["curve_ms"]=1000*(perf_counter()-start)-profile.get("ik_ms",0)
        if u is None:
            return None,reason
        start=perf_counter()
        status,_=motion.check(pl,b,state,u,"withdraw")
        if status!="clear":
            return None,status
        profile["screen_ms"]=1000*(perf_counter()-start)
        gaps=sweep(pl,b,state,u,scene,profile)
        record.update(profile)
        record.update(gaps,guard_ms=1000*(perf_counter()-tic))
        if not safe(gaps):
            return None,"margin"
        fresh=fb.Robot.read(t)
        if any(not np.array_equal(getattr(state,k),getattr(fresh,k)) for k in ("q","velocity","ctrl")):
            return None,"stale"
        return u,"ready"



class MultiStart(Planner):
    """Retry the identical constrained target. Keep all Planner.generate safety checks."""
    def ik(self,start,point):
        q=super().ik(start,point)
        if q is None:
            self.extra=True
            for init in ((self.p.lo+self.p.hi)*.5,start*np.array([0,1,1,1,-1,1])):
                q=super().ik(init,point)
                if q is not None:
                    break
        return q


class Integrated(Guard):
    def __init__(self):
        super().__init__()
        self.retry=False
        self.instance=None

    def planner(self,*args):
        self.instance=MultiStart(*args)
        return self.instance

    def review(self,t,r,model,seed,first,items):
        """Confirm an uncertain single-cube track in two independent calibrated views."""
        refuse=(None,items,"scene")
        if len(items)!=2 or not any(x.class_name==first.name and x.status=="visible" for x in items):
            return refuse
        possible=[x for x in items if x.class_name=="block" and x.status=="uncertain"]
        if len(possible)!=1:
            return refuse
        self.retry=True
        reference=possible[0].position
        cam=t.m.cam_pos[t.top].copy()
        try:
            for shift in ([0.,-.014,0.],[-.014,0.,0.]):
                t.m.cam_pos[t.top]=cam+shift
                t.mj.mj_forward(t.m,t.d)
                _,(b,status)=bins.observe(t,r,seed,0)
                obs,objects,status=bins.cam.servo.initial(t,r,model,seed,"block")
                if (obs is None or len(objects)!=2 or not bins.consistent(first,b)
                    or not any(x.class_name==first.name for x in objects)
                    or np.linalg.norm(b.center-first.center)>.004
                    or np.linalg.norm(obs.item.position-reference)>.004):
                    return refuse
                reference=obs.item.position
            return obs,objects,status
        finally:
            t.m.cam_pos[t.top]=cam
            t.mj.mj_forward(t.m,t.d)
