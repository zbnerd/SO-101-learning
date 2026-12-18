"""9q-c/e. Reuse the complete frozen benchmark, including supervisor and audit."""
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np

import phase09_sight as view
import phase09_sight_motion as motion
import phase09_place_scan as scan
from phase09_range import Classical, Record, bins, cam, Stop

ANGLES = (-1.4,1.4)
OPTIONS = tuple(s*x for x in (.35,.70,1.05,1.4) for s in (-1,1))


class Sight(Classical):
    def __init__(self,args,seed,method,scan=None):
        super().__init__(*args,seed)
        self.connect("fsm","fsm",None,None,None)
        self.tape = Record(self.t,self)
        self.row,self.log = {},[]
        self.mode,self.scan = method,scan
        self.active = method in "BDE"
        self.multi = method in "CDE"
        self.plans,self.looks,self.readings = [],[],[]
        self.plan_compare = False

    def read_bin(self,t,r,seed,frame):
        initial = self.c.state=="OBSERVE"
        post = self.c.state=="VERIFY_DESTINATION"
        if not (initial or post):
            return view.observe(t,r,seed,frame)
        def sample(i):
            tic = perf_counter()
            packet,(b,status) = view.observe(t,r,seed,i)
            log = dict(state=self.c.state,stamp=self.sim,top=status,selected="top",
                       why=status,fused=int(status=="clear"),attempt=len(self.looks))
            result = packet,(b,status)
            if initial:
                xyz,blank,foreground = bins.cloud(packet)
                rim = foreground & (xyz[:,:,2]>.043) & (xyz[:,:,2]<.055)
                # Aggregate silhouettes for audit. Never consumed by the controller.
                arm = blank[:,:,2]>.060
                cells = lambda x: x.reshape(48,4,64,4).any((1,3))
                labels = cells(arm).astype(int)+2*cells(rim)
                log.update(rim_px=rim.sum(),arm_px=arm.sum(),
                           silhouettes="".join(map(str,labels.ravel().tolist())))
            if self.multi:
                packs = view.acquire(t,r,seed,i,view.SETS["TSS"],result)
                fused,info = view.fuse(packs,view.SETS["TSS"])
                log.update(info)
                result = fused or (packet,(None,info["why"]))
            b = result[1][0]
            if b:
                log.update(name=b.name,x=b.center[0],y=b.center[1],conf=b.confidence)
            log["ms"] = 1000*(perf_counter()-tic)
            self.readings.append(log)
            return result
        packet,(b,why) = sample(frame)
        if initial and self.scan is not None:
            choices = list(ANGLES)
            if self.scan=="adaptive":
                yaw = view.choose(packet,OPTIONS)
                choices = [yaw, -np.sign(yaw)*1.4]
            elif self.scan!="both":
                choices = [self.scan]
            if why!="clear":
                for angle in choices:
                    self.observed(frame=frame)
                    motion.turn(self,angle,packet)
                    packet,(b,why) = sample(10+len(self.looks))
                    if why=="clear":
                        break
                self.observed(frame=frame)
                motion.turn(self,0.,packet)
            raise Stop("scan_only")
        if initial and self.active and not self.looks and why!="clear":
            for angle in ANGLES:
                if why in ("occupied","ambiguous","occupied_ray","conflict","disagreement"):
                    raise Stop("bin_"+why)
                self.observed(frame=frame)
                motion.turn(self,angle,packet)
                packet,(b,why) = sample(10+len(self.looks))
                if why=="clear":
                    break
            if why!="clear":
                raise Stop("bin_"+why)
        if initial and why=="clear":
            offset = view.CAMERAS[self.readings[-1]["selected"]]
            if offset:
                self.stack.enter_context(view.shift(t,offset))
        return packet,(b,why)

    def prepare(self):
        original = cam.route
        with ExitStack() as self.stack:
            if self.mode=="E":
                self.stack.enter_context(patch.object(cam,"route",lambda *a: motion.approach(
                    original,self.plans,self.first,*a)))
            return super().prepare()

    def perform(self,home=False):
        def make(*args):
            self.guard.instance = obj = motion.Search(*args)
            obj.log = self.plans
            if self.mode=="E":
                obj.link_clear = motion.link_clear
            return obj
        self.guard.planner = make

        with ExitStack() as steps:
            steps.enter_context(patch.object(bins,"observe",self.read_bin))
            if self.mode=="E":
                steps.enter_context(patch.object(scan,"depths",lambda *a: view.crop(
                    *a,self.guard.instance.bin.center)))
            return super().perform(home)

    def transport(self,plan):
        pl,u,why = super().transport(plan)
        if self.plan_compare and pl is not None:
            for method in ("A","B","C","D","R192"):
                log,_,_ = pl.generate(method,self.seed)
                self.plans[-1]["shadow"] = 1
        if self.mode=="E" and u is None and why in ("budget","blocked","envelope","self_table","via_ik"):
            for method in ("C","R192"):
                pl,u,why = plan(method)
                if u is not None or why=="stale":
                    break
        return pl,u,why
