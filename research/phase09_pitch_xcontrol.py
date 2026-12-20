"""9x independent variants. Reuse the unaltered G/H sensing, E lookahead and FSM."""
from time import perf_counter
from copy import copy
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from phase09_pitch_search import Adaptive,chain,arm,cam,fb,bins
from phase09_gates_control import view,motion,aligned
from phase09_withdraw_policy import MultiStart
from phase09_pitch_xbounds import support,trusted,reliable


class Envelope(MultiStart):
    """Use a circumscribed destination box. Leave all external obstacles and pads intact."""
    def __init__(self,*args,owner):
        super().__init__(*args)
        self.owner=owner
        b=self.bin
        self.base=self.sizes[0].copy()
        self.axes,width=support(b)
        self.refined=trusted(b) and b.name=="square_bin"
        if self.refined:
            self.sizes[0,:2]=width[[0,4]]+.012
            self.sizes[0,2]=self.centers[0,2]=max(.05,b.height)/2
        self.stats=dict(broad=0,precise=0,cache_hits=0,checks600=0,wall600=0.)
        self.z_safe=max(self.z_safe,self.sizes[0,2]*2+self.below)
        self.memo={}
        owner.tape.db.event("motion",name="bin_extent",before=self.base,after=self.sizes[0],
              center=b.center,error=b.uncertainty,pad=self.pad_margin,payload=self.payload_margin,
              obstacles=self.obstacles,refined=self.refined,forecast=owner.forecast)
        owner.checklog.append(dict(stage="extent",forecast=int(owner.forecast),refined=int(self.refined),
              bin_x=b.center[0],bin_y=b.center[1],sigma=b.uncertainty,bin_yaw=b.yaw,
              old_x=self.base[0],old_y=self.base[1],new_x=self.sizes[0,0],new_y=self.sizes[0,1]))
        self.radius=np.linalg.norm(self.sizes,axis=1)

    def edge(self,q0,q1):
        if self.owner.arm_id!="L":
            return super().edge(q0,q1)
        steps=max(1,int(np.ceil(np.max(abs(q1-q0))/.035)))
        for q in np.linspace(q0,q1,steps+1)[1:]:
            _,c,e,alarm=self.boxes(q)
            self.stats["broad"]+=1
            if alarm or not np.isfinite(c).all() or not np.isfinite(e).all() or c[-1,2]-e[-1,2]<=self.payload_margin:
                return False
            # Broad separation gives a lower bound. Ambiguous pairs always go to inspect.
            delta=abs(c[:,None]-self.centers)
            radius=np.linalg.norm(e,axis=1)[:,None]+self.radius
            if (np.linalg.norm(delta,axis=2)>radius+self.payload_margin).all():
                continue
            if ((delta-e[:,None]-self.sizes).max(2)>self.payload_margin).all():
                continue
            self.stats["precise"]+=1
            _,dist,alarm,_,_=self.inspect(q)
            if alarm or dist<=0:
                return False
        return True

    def inspect(self,q):
        # Cache only exact identical FK probes within one planner. Never reuse a live approval.
        if self.owner.arm_id!="L":
            return super().inspect(q)
        key=np.asarray(q,dtype=float).tobytes()
        if key in self.memo:
            self.stats["cache_hits"]+=1
            return self.memo[key]
        answer=super().inspect(q)
        if len(self.memo)<4000:
            self.memo[key]=answer
        return answer

    def servo(self,u):
        # Detached arm predicts the commanded sweep. Follow the original live interpolation.
        tic=perf_counter()
        p=self.p
        mj,m,_,_,(qa,ua,lo,hi)=p.empty
        d=copy(p.d)
        fb.scenes.reset(mj,m,d,qa,ua,arm.h.sample(0,"empty"))
        va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
        s=self.state
        d.qpos[qa],d.qvel[va],d.ctrl[ua],d.qacc_warmstart[va]=s.q,s.velocity,s.ctrl,s.warm
        mj.mj_forward(m,d)
        worst=float("inf")
        for cmd in u:
            prev=d.ctrl[ua].copy()
            for n in range(1,21):
                d.ctrl[ua]=prev+(cmd-prev)*(n/20)
                mj.mj_step(m,d)
                self.stats["checks600"]+=1
                q=d.qpos[qa]
                if d.ncon or d.warning.number.any() or not np.isfinite(q).all() or (q<lo).any() or (q>hi).any():
                    self.stats["wall600"]=perf_counter()-tic
                    return "preview_servo"
                # The unloaded model has no cube. Preserve the measured aperture for the held envelope.
                test=q.copy()
                test[5]=s.q[5]
                _,distance,contact,_,_=super().inspect(test)
                worst=min(worst,distance)
                if contact or distance<=0:
                    self.stats["wall600"]=perf_counter()-tic
                    return "preview_clearance"
        self.stats.update(wall600=perf_counter()-tic,min600=worst)
        return "clear"

    def generate(self,method,seed,rise=0):
        self.memo.clear()
        self.stats=dict.fromkeys(self.stats,0)
        tic=perf_counter()
        info,u,pts=super().generate(method,seed,rise)
        if self.refined and info["planned"] and not self.owner.forecast:
            reason=self.servo(u)
            if reason!="clear":
                info.update(status=reason,planned=0)
        self.owner.log_check("carry",info["status"],tic,**self.stats,checked=self.checks,
               margin=info.get("clear_mm"),planned=info["planned"],forecast=int(self.owner.forecast))
        return info,u,pts


class Fusion(Adaptive):
    def configure(self,key):
        self.arm_id=key
        self.checklog=[]
        # E runs automatic pitch plus T5 in Adaptive.rank. F is the 9s observation switch.
        super().configure("E")
        self.label="F"

    def log_check(self,stage,result,tic,**values):
        row=dict(stage=stage,result=result,ms=1000*(perf_counter()-tic),**values)
        self.checklog.append(row)
        self.tape.db.event("event",name="fusion",**row)

    def prepare(self):
        self.primary=self.guard.review
        self.guard.review=self.review
        return super().prepare()

    def review(self,t,r,model,s,b,items):
        out=super().review(t,r,model,s,b,items)
        if out[0] is not None or self.arm_id not in "KL" or not trusted(b):
            return out
        cubes=[o for o in items if o.class_name=="block"]
        if len(items)!=2 or len(cubes)!=1 or not any(o.class_name==b.name for o in items):
            return out
        x=cubes[0]
        if x.status not in ("uncertain","occluded") or x.confidence<.6 or x.uncertainty_mm is None:
            return out
        tic=perf_counter()
        # No robot motion. Require independent corroboration from both opposite virtual views.
        previous=x.position[:2]
        for delta in (-.11,.11):
            with view.shift(t,delta):
                packet,(other,why)=view.observe(t,r,s,8)
                observed,objects,status=cam.servo.initial(t,r,model,s,"block")
                valid=(aligned(packet,t.m.cam_pos[t.top,1]) and other is not None and trusted(other)
                       and bins.consistent(b,other) and np.linalg.norm(b.center-other.center)<=.004
                       and observed is not None and len(objects)==2 and any(o.class_name==b.name for o in objects))
                if valid:
                    candidate=observed.item
                    valid=reliable(np.mean(x.dimensions[:2]),previous,np.mean(candidate.dimensions[:2]),candidate.position[:2])
                if not valid:
                    self.log_check("recheck","insufficient",tic,offset=delta,bin=why,target=status)
                    return out
                previous=candidate.position[:2]
        self.log_check("recheck","confirmed",tic)
        self.extra_view=2
        return observed,objects,status

    def rank(self,p,s,items,cs):
        if self.arm_id=="I":
            return super().rank(p,s,items,cs)
        old=fb.safe
        def gate(planner,state,u,objects):
            begin=perf_counter()
            code=old(planner,state,u,objects)
            self.log_check("broad",code,begin)
            if code not in ("initial_interference","path") or not trusted(self.first) or len(objects)!=2:
                return code
            if sorted(o.class_name for o in objects)!=sorted(["block",self.first.name]):
                return code
            begin=perf_counter()
            b=replace(self.first,height=max(.05,self.first.height))
            with patch.object(motion,"support",support):
                status=motion.refined_gate(b,planner,state,u,objects)
            self.log_check("support600",status,begin,prior=code)
            return status
        with patch.object(fb,"safe",gate):
            return super().rank(p,s,items,cs)

    def hooks(self,stack):
        super().hooks(stack)
        if self.arm_id!="I":
            def forecast(*args):
                return Envelope(*args,owner=self)
            def live(*args):
                self.guard.instance=pl=Envelope(*args,owner=self)
                return pl
            stack.enter_context(patch.object(chain,"MultiStart",forecast))
            self.guard.planner=live
