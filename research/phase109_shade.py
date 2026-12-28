"""Stationary overhead parallax after a failed target observation. No truth or seed selectors."""
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch
import numpy as np

from phase109_span import Span,Early,first,Stop,certified
from phase109_firstgate import check
from phase109_glimpsefront import outside,associated,witness
from phase109_twincheck import residual
from phase09_gates_control import view,cam,VETO,bins
from phase09_pitch_yworld import Scene

# Alternative fixed overhead stations, same intrinsics, height and vertical axis.
# Moving along X changes parallax even when a previous Y sweep follows the arm.
STATIONS=((.35,0.),(-.09,0.),(.35,.14),(.35,-.14),(-.09,.14),(-.09,-.14),
          (.13,.14),(.13,-.14))


@contextmanager
def station(t,xy):
    j=t.top
    before=t.m.cam_pos[j].copy()
    try:
        t.m.cam_pos[j,:2]=xy
        t.mj.mj_forward(t.m,t.d)
        yield
    finally:
        t.m.cam_pos[j]=before
        t.mj.mj_forward(t.m,t.d)


def calibrated(packet,xy):
    data,refs=packet
    z,c=data['top']
    return (np.linalg.norm(c.origin-np.r_[xy,.87])<.001 and abs(c.fovy-48)<1e-5
            and abs(c.rotation[2,2]-1)<1e-6 and np.isfinite(c.rotation).all()
            and all(data[k][0].shape==refs[k].shape==tuple(data[k][1].shape)
                    and np.isfinite(data[k][0]).all() and np.isfinite(refs[k]).all()
                    and (data[k][0]>0).all() and (refs[k]>0).all() for k in ('top','front')))


def same_bin(a,b):
    return certified(b) and bins.consistent(a,b) and np.linalg.norm(b.center-a.center)<=.004


def frozen(agent,tick,state):
    if (agent.tape.steps!=tick or agent.s.latched or
            any(not np.array_equal(a,b) for a,b in zip(state,agent.robot()[:3]))):
        raise Stop('shade_stale')


class Remember(Early):
    def sense(self,t,r,s,frame):
        result=super().sense(t,r,s,frame)
        if self.c.state=='OBSERVE':
            self.source=result
        return result


class Shade(Span,Remember):
    attempted=False
    reviewing=False
    pending=None
    source=None

    def survey(self,xy,b,guide,clouds):
        t,r,s=self.t,self.r,self.seed
        packet,(other,status)=view.observe(t,r,s,175)
        if not calibrated(packet,xy) or status in VETO:
            raise Stop('shade_calibration_or_conflict')
        if status!='clear' or other is None or not certified(other):
            return 'rim_'+status,None
        if not same_bin(b,other):
            raise Stop('shade_bin_disagreement')
        if check(other,self.robot()[0][0])['status']!='continue_checks':
            raise Stop('shade_shoulder')
        pair=outside(packet,other.center)
        clouds.append(pair)
        tracker=cam.servo.policy.Tracker()
        votes=[]
        for j in range(5):
            sample,orphan,data,refs,_=cam.servo.watch.sample(t,r,self.model,s,180+j)
            if not calibrated((data,refs),xy):
                raise Stop('shade_calibration')
            items=tracker.update([o.item for o in sample])
            if len(items)>2 or any(it.status=='visible' and it.class_name not in ('block',b.name) for it in items):
                raise Stop('shade_foreign')
            if orphan or sorted(o.class_name for o in items)!=sorted(('block',b.name)):
                return 'unassigned' if orphan else 'identity',None
            if any(x.status!='visible' for x in items):
                return 'incomplete',None
            if j<2:
                continue
            target,why=cam.servo.policy.choose(items,'block')
            if target is None or not associated(target,guide,pair):
                return 'association',None
            votes.append(items)
            anchor=next(o for o in sample if o.item is target)
        anchor.stamp=0.
        return 'visible',(xy,packet,other,votes,anchor)

    def confirm_views(self,b,reason):
        if self.attempted or self.s.latched or self.conflict or not certified(b):
            return None
        self.attempted=True
        start=perf_counter()
        tick=self.tape.steps
        state=tuple(x.copy() for x in self.robot()[:3])
        packet,(old,status)=self.source
        if status!='clear' or not same_bin(b,old):
            return None
        clouds=[outside(packet,b.center)]
        guide=witness(*clouds[0])
        self.record('shade_start',status=reason,front_n=len(clouds[0][0]),top_n=len(clouds[0][1]),
                    found=int(guide is not None))
        if guide is None:
            return None
        # Every foreground return from the existing target cameras remains evidence.
        # In particular, unmatched fragments must fit the same confirmed object.
        for step,_,_,_,data in self.tape.packets:
            if step!=tick:
                continue
            from phase09_instances import Camera
            unpacked={}
            refs={}
            for key in ('top','front'):
                z,ref,c=data[key]
                unpacked[key]=(z,Camera(c[:3],c[3:12].reshape(3,3),c[-1],z.shape))
                refs[key]=ref
            clouds.append(outside((unpacked,refs),b.center))
        chosen=[]
        for i,xy in enumerate(STATIONS):
            with station(self.t,xy):
                code,evidence=self.survey(xy,b,guide,clouds)
            frozen(self,tick,state)
            self.record('shade_view',idx=i,x=xy[0],y=xy[1],status=code,
                        wall_ms=1000*(perf_counter()-start))
            if evidence is None:
                continue
            chosen.append(evidence)
            if len(chosen)<2:
                continue
            graph=Scene()
            for pos,_,_,votes,_ in chosen:
                for items in votes:
                    if not graph.update(items,b.name,self.sim,0,str(pos)):
                        raise Stop('shade_track_conflict')
            if not graph.ready(self.sim,6) or not same_bin(chosen[0][2],chosen[1][2]):
                raise Stop('shade_pair_conflict')
            pos,packet,other,votes,anchor=evidence
            center=anchor.item.position[:2]
            for front,top in clouds:
                if len(front)+len(top) and residual(front,top,center)['status']!='clear':
                    raise Stop('shade_unexplained')
            updated=replace(other,uncertainty=max(b.uncertainty,*(v[2].uncertainty for v in chosen)))
            if check(updated,self.robot()[0][0])['status']!='continue_checks':
                raise Stop('shade_shoulder')
            self.record('shade_confirm',status='confirmed',x=pos[0],y=pos[1],block_x=center[0],
                        block_y=center[1],views=i+1,error_mm=1000*np.linalg.norm(center-guide),
                        wall_ms=1000*(perf_counter()-start))
            self.extra_view=2
            self.packet=(tick,self.robot()[:3],updated,packet)
            return (anchor,votes[-1],'ready'),(packet,(updated,'clear')),state,tick
        return None

    def sense(self,t,r,s,frame):
        try:
            return super().sense(t,r,s,frame)
        except Stop as exc:
            # Exhausted camera search is the only retry here. No contact, safety,
            # identity, unassigned-pixel, motion or supervisor veto can be retried.
            if (str(exc)!='pair_unverified' or self.c.state!='OBSERVE' or self.source is None
                    or self.s.latched or self.conflict):
                raise
            proof=self.confirm_views(self.source[1][0],str(exc))
            if proof is None:
                raise
            self.pending=proof
            return proof[1]

    def rescue(self,b,reason,failed):
        proof=self.confirm_views(b,reason)
        if proof is None:
            return failed
        self.first=proof[1][1][0]
        self.observed(bin=self.first)
        return proof[0]

    def review(self,t,r,model,s,b,items):
        self.reviewing=True
        try:
            result=super().review(t,r,model,s,b,items)
        finally:
            self.reviewing=False
        if (self.c.state!='SELECT_TARGET' or result[0] is not None or self.source is None
                or len(items)>2 or any(x.status=='visible' and x.class_name not in ('block',b.name) for x in items)):
            return result
        return self.rescue(b,'target_scene',result)

    def hooks(self,stack):
        super().hooks(stack)
        original=cam.servo.initial

        def select(t,r,model,s,name):
            if self.c.state=='SELECT_TARGET' and not self.reviewing and self.pending is not None:
                answer,_,state,tick=self.pending
                self.pending=None
                frozen(self,tick,state)
                return answer
            answer=original(t,r,model,s,name)
            if (self.c.state=='SELECT_TARGET' and not self.reviewing and self.source is not None
                    and answer[2]=='not_observed' and len(answer[1])==1
                    and answer[1][0].class_name==self.first.name):
                return self.rescue(self.first,'target_not_observed',answer)
            return answer
        stack.enter_context(patch.object(cam.servo,'initial',select))
