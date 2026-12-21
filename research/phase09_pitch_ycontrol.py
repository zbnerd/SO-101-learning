"""Phase 9y. Sensor-only extensions around the frozen J controller. No world labels."""
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase09_pitch_xcontrol import Fusion, trusted, bins, cam, view, aligned
from phase09_gates_control import Stop, motion, VETO
from phase09_pitch_yworld import Scene, view_score, need


class Observer(Fusion):
    def configure(self,variant):
        super().configure("J")
        self.variant=variant
        self.decisions=[]
        self.replanned=False
        self.world=Scene()

    def note(self,phase,result,**kw):
        row=dict(phase=phase,result=result,sim_s=self.sim,**kw)
        self.decisions.append(row)
        self.tape.db.event("event",name="observe_request",**row)

    def virtual(self,t,r,s,f):
        # Score stationary, calibrated cameras. A rejected arm path is never issued.
        keys={}
        start=perf_counter()
        for i,dy in enumerate((-.085,.085,-.23,.23)):
            with view.shift(t,dy):
                packet,(b,status)=view.observe(t,r,s,f+30+i)
                if not aligned(packet,dy) or status in VETO:
                    raise Stop("bin_"+status if status in VETO else "calibration")
                pts,hidden=view.points(packet)
                score=view_score(b.coverage,len(pts),1000*b.uncertainty,0.,trusted(b)) if b is not None else None
                self.note("fixed_view",status,offset=dy,score=score,points=len(pts),hidden=hidden)
                keys[dy]=(packet,(b,status),pts,hidden,0.)
        valid=[x for x in self.decisions if x["phase"]=="fixed_view" and x["score"] is not None]
        if len(valid)<2:
            return None
        fused,info=view.fuse(keys,tuple(keys))
        if not fused or fused[1][0] is None or not trusted(fused[1][0]):
            return None
        for candidate in sorted(valid,key=lambda x:-x["score"]):
            dy=candidate["offset"]
            with view.shift(t,dy):
                packet,(b,status)=view.observe(t,r,s,f+40)
                if status in VETO or not aligned(packet,dy):
                    raise Stop("calibration_or_conflict")
                if b is None or not trusted(b) or not bins.consistent(b,fused[1][0]) or np.linalg.norm(b.center-fused[1][0].center)>.004:
                    continue
                obs,items,status=cam.servo.initial(t,r,self.model,s,"block")
                if obs is None or len(items)!=2 or not any(o.class_name==b.name for o in items):
                    continue
            self.views.append(dict(top="blind_zone",selected="aux",why="clear",frame=f+40,
                sim_s=self.sim,ms=(perf_counter()-start)*1000,points=candidate["points"],
                uncertainty_mm=1000*b.uncertainty,x=b.center[0],y=b.center[1],conf=b.confidence))
            self.note("nbv","confirmed",offset=dy,score=candidate["score"],request=need("blind_zone"))
            self.stack.enter_context(view.shift(t,dy))
            return packet,(b,"clear")
        return None

    def look(self,a,angle,packet):
        robot=motion.fb.Robot.read(self.t)
        current=robot.ctrl[0]
        attempts=[]
        pts,_=view.points(packet)
        rim=pts[(pts[:,2]>.043)&(pts[:,2]<.055)]
        rays=np.arctan2(rim[:,1],rim[:,0])
        for goal in dict.fromkeys((angle,(current+angle)/2,current+.25*(angle-current),-angle)):
            if abs(goal-current)<1e-6:
                continue
            tic=perf_counter()
            u=motion.yaw_path(robot,goal)
            log={}
            result=motion.preview(self.p,robot,u,log,packet)
            visibility=float(np.mean(abs(np.angle(np.exp(1j*(rays+goal))))>=.47)) if len(rays) else 0.
            score=view_score(visibility,len(pts),4.,
                             abs(current-goal),result=="clear")
            self.note("arm_view",result,angle=goal,score=score,visible=visibility,seconds=len(u)/30,**log)
            if result=="blind_zone":
                self.looks.append(dict(angle=goal,rad=abs(current-goal),planned_s=len(u)/30,arrived=0,
                                       status=result,compute_ms=1000*(perf_counter()-tic),**log))
                raise Stop(result)
            if score is not None:
                attempts.append((score,goal))
        chosen=max(attempts)[1] if attempts else angle
        self.note("arm_choice","preview" if attempts else "recheck",angle=chosen)
        return self.original_turn(a,chosen,packet)

    def sense(self,t,r,s,frame):
        if self.variant not in "EG" or self.c.state!="OBSERVE":
            return super().sense(t,r,s,frame)
        start=self.sim
        self.original_turn=motion.turn
        with patch.object(motion,"turn",self.look):
            try:
                return super().sense(t,r,s,frame)
            except Stop as exc:
                if str(exc)!="blind_zone" or self.sim!=start or self.s.latched:
                    raise
                extra=self.virtual(t,r,s,frame)
                if extra is not None:
                    return extra
                raise

    def confirm_auxiliary_views(self,t,r,model,s,b,items,request):
        # Restricted to one known cube and a known empty bin. No orphan deletion.
        blocks=[o for o in items if o.class_name=="block"]
        if (b is None or not trusted(b) or len(items)!=2 or len(blocks)!=1 or
                not any(o.class_name==b.name for o in items)):
            return None
        center=blocks[0].position.copy()
        votes=Scene()
        n=5 if self.variant in "DG" else 3
        base=t.m.cam_pos[t.top,1]
        proof=None
        for shift in (-.043,.043):
            with view.shift(t,shift):
                packet,(other,status)=view.observe(t,r,s,70+n)
                if (not aligned(packet,base+shift) or other is None or not trusted(other) or
                    not bins.consistent(b,other) or np.linalg.norm(b.center-other.center)>.004):
                    self.note("confirmation","bin_veto",request=request,offset=shift)
                    return None
                tracker=cam.servo.policy.Tracker()
                for i in range(n):
                    sample,orphan,data,refs,ms=cam.servo.watch.sample(t,r,model,s,80+i)
                    current=tracker.update([z.item for z in sample])
                    target,why=cam.servo.policy.choose(current,"block")
                    if (not aligned((data,refs),base+shift) or orphan or len(current)!=2 or
                            sorted(x.class_name for x in current)!=sorted([b.name,"block"]) or
                            any(x.status!="visible" for x in current)):
                        self.note("confirmation","unverified",request=request,offset=shift,orphan=orphan)
                        return None
                    if i<2:
                        continue
                    if target is None or np.linalg.norm(target.position-center)>.004:
                        self.note("confirmation","identity_veto",request=request,offset=shift)
                        return None
                    if not votes.update(current,b.name,self.sim,orphan,shift):
                        self.note("confirmation","track_veto",request=request,offset=shift)
                        return None
                    anchor=next(o for o in sample if o.item is target)
                    anchor.stamp=0.
                    proof=anchor,current,other
        self.tape.db.event("graph",**votes.report())
        if not votes.ready(self.sim,2*(n-2)):
            return None
        self.note("confirmation","confirmed",request=request,frames=n*2)
        return proof

    def review(self,t,r,model,s,b,items):
        start=len(self.tape.detections)
        result=super().review(t,r,model,s,b,items)
        if result[0] is not None:
            return result
        if any(z[1] for z in self.tape.detections[max(0,start-3):]):
            self.note("confirmation","retain_unknown",request="target_identity")
            return result
        proof=self.confirm_auxiliary_views(t,r,model,s,b,items,need("target_scene"))
        if proof is None:
            return result
        self.extra_view=2
        return proof[0],proof[1],"ready"

    def rank(self,p,s,items,cs):
        self.world.update(items,self.first.name,self.sim)
        self.tape.db.event("graph",**self.world.report())
        previous=super().rank(p,s,items,cs)
        if self.variant not in "FG" or previous[0] is not None or self.replanned or not need(previous[-1]):
            return previous
        if not self.world.ready(self.sim,1):
            self.note("route","unchanged_unknown")
            return previous
        if not any(x["reason"].startswith(("carry_","place_","home_","entry_")) for x in self.choices):
            return previous
        self.replanned=True
        self.note("route","request",request=need(previous[-1]))
        proof=self.confirm_auxiliary_views(self.t,self.r,self.model,self.seed,self.first,items,need(previous[-1]))
        if proof is None:
            return previous
        anchor,objects,newbin=proof
        # Replan with updated destination only. Keep the original target, pose, masks and clearance.
        # Never lower the earlier uncertainty. Do not change the motion approval sequence.
        from dataclasses import replace
        before=self.first
        self.first=replace(newbin,uncertainty=max(newbin.uncertainty,
                           before.uncertainty+np.linalg.norm(before.center-newbin.center)))
        if not trusted(self.first):
            self.first=before
            return previous
        db=self.tape.db
        store=db.arrays
        off=len(self.choices)
        mark=len(self.waypoints)
        def distinct(channel,name,**data):
            return store(channel,"second_"+name if name.startswith("candidate") else name,**data)
        with patch.object(db,"arrays",distinct):
            result=super().rank(p,s,items,cam.geo.proposals(self.last_obs))
        for row in self.choices[off:]+self.waypoints[mark:]:
            row["rank"]+=off
        self.note("route","found" if result[0] is not None else "unverified",offset=off)
        return result
