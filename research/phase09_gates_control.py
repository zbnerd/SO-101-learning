"""Sensor-only alternatives. No ablated test is ever installed as an execution gate."""
from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import numpy as np

import phase09_sight as view
import phase09_sight_motion as motion
from phase09_fsm_task import cam, fb, bins, Stop, arm
from phase09_gates_entry import arc, ORIGINAL
from phase09_reflex_roll import Controlled

LABELS={"A":"Classical","B":"fixed views","C":"confirm track","D":"geometry and IK",
        "E":"active","F":"combined","G":"combined + frozen C7"}
VETO={"conflict","disagreement","occupied","ambiguous","occupied_ray","blocked_view"}


def aligned(packet,offset=0.):
    depth,cal=packet[0]["top"]
    return (np.isfinite(depth).all() and np.linalg.norm(cal.origin-[.13,offset,.87])<.001 and
            abs(cal.fovy-48)<1e-5 and abs(cal.rotation[2,2]-1)<1e-6)


def corroborate(t,r,model,s,b,items):
    """A refused frame contributes no motion authority. Require two complete new views."""
    refuse=None,items,"scene"
    blocks=[o for o in items if o.class_name=="block"]
    if len(blocks)!=1 or len(items)!=2 or not any(o.class_name==b.name for o in items):
        return refuse
    prev=blocks[0].position
    for dy in (-.07,.07):
        with view.shift(t,dy):
            packet,(other,why)=view.observe(t,r,s,0)
            if not bins.consistent(b,other) or np.linalg.norm(b.center-other.center)>.004:
                return refuse
            found,objects,why=cam.servo.initial(t,r,model,s,"block")
            if found is None or len(objects)!=2 or not any(o.class_name==b.name for o in objects):
                return refuse
            if np.linalg.norm(found.item.position-prev)>.004:
                return refuse
            prev=found.item.position
    return found,objects,why


def curve(p,start,target,z,jaw,frames,bias=.0014):
    original=ORIGINAL(p,start,target,z,jaw,frames,bias)
    if original is None and z==.068 and frames==32:
        return arc(p,start,target,z,jaw,frames,pitch=.08)
    return original


class Trial(Controlled):
    def sense(self,t,r,s,frame):
        if self.c.state!="OBSERVE":
            return view.observe(t,r,s,frame)
        def acquire(f):
            tic=perf_counter()
            packet,(b,status)=view.observe(t,r,s,f)
            if not aligned(packet):
                raise Stop("calibration")
            data=dict(top=status,selected="top")
            if self.label in "BFG" and status not in VETO:
                keys=view.SETS["TSS"]
                packs=view.acquire(t,r,s,f,keys,(packet,(b,status)))
                if not all(aligned(packs[k][0],view.CAMERAS[k]) for k in keys):
                    raise Stop("calibration")
                fused,info=view.fuse(packs,keys)
                data.update(info)
                if not fused or status!="clear":
                    packet,(b,status)=fused or (packet,(None,info["why"]))
                else:
                    data["selected"]="top"
            data.update(frame=f,why=status,ms=(perf_counter()-tic)*1000,sim_s=self.sim,
                        points=len(view.points(packet)[0]),uncertainty_mm=1000*b.uncertainty if b else None)
            self.views.append(data)
            return packet,(b,status)
        result=acquire(frame)
        if self.label in "EFG" and not self.looks and result[1][1]!="clear":
            yaw=view.choose(result[0],(-1.4,1.4))
            for angle in (yaw,-yaw):
                if result[1][1] in VETO:
                    raise Stop("bin_"+result[1][1])
                self.observed(frame=frame)
                motion.turn(self,angle,result[0])
                result=acquire(10+len(self.looks))
                if result[1][1]=="clear":
                    break
            if result[1][1]!="clear":
                raise Stop("bin_"+result[1][1])
        if result[1][1]=="clear":
            offset=view.CAMERAS[self.views[-1]["selected"]]
            if offset:
                self.stack.enter_context(view.shift(t,offset))
        return result

    def review(self,t,r,model,s,b,items):
        old=self.primary(t,r,model,s,b,items)
        if old[0] is not None:
            return old
        found=corroborate(t,r,model,s,b,items)
        self.extra_view=int(found[0] is not None)
        return found

    def approach(self,p,state,items,options):
        tic=perf_counter()
        out=self.original(p,state,items,options)
        self.plans.append(dict(phase="reach",status=out[-1],ms=1000*(perf_counter()-tic)))
        if out[0] is not None or out[-1] not in ("initial_interference","path"):
            return out
        # New waypoints only. Keep the 9q 16-plane enclosure, calibration allowance,
        # 12 mm horizontal and 8 mm vertical clearance and every substep preview.
        candidates=deepcopy(options)
        for c in candidates:
            c.q=None
            c.pre[2]+=.005
        tic=perf_counter()
        with patch.object(fb,"safe",lambda *a: motion.refined_gate(self.first,*a)):
            alt=self.original(p,state,items,candidates)
        self.plans.append(dict(phase="raised_convex",status=alt[-1],ms=1000*(perf_counter()-tic)))
        return alt

    def prepare(self):
        with ExitStack() as self.stack:
            if self.label!="A":
                self.stack.enter_context(patch.object(bins,"observe",self.sense))
            if self.label in "CFG":
                self.primary=self.guard.review
                self.guard.review=self.review
            if self.label in "DFG":
                self.original=cam.route
                self.stack.enter_context(patch.object(cam,"route",self.approach))
            return super().prepare()

    def grasp_segment(self,stage,*args):
        if self.label in "DFG" and stage=="approach":
            with patch.object(arm,"path",curve):
                return super().grasp_segment(stage,*args)
        return super().grasp_segment(stage,*args)

    def transport(self,plan):
        if self.label not in "DFG":
            return super().transport(plan)
        pl,u,status=super().transport(plan)
        if u is None and status in ("budget","envelope","blocked","via_ik"):
            for method in ("C","R192"):
                pl,u,status=plan(method)
                if u is not None or status=="stale":
                    break
        return pl,u,status

    def perform(self,home=False):
        self.looks,self.views,self.plans=[],[],[]
        self.extra_view=0
        if self.label in "DFG":
            def make(*args):
                self.guard.instance=pl=motion.Search(*args)
                pl.log=self.plans
                return pl
            self.guard.planner=make
        return super().perform(home)
