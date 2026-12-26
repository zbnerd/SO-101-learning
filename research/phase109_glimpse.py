"""One extra request only after an unresolved target at HOME. No scene identifiers as keys."""
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import numpy as np
from phase09_gates_control import view, Stop, VETO, aligned, cam, bins
from phase10_zone_control import Guided
from phase109_roinew import Region,first
from phase109_firstgate import check
from phase109_shell import certified
from phase109_glimpsefront import signature,outside,witness,associated

# Fixed Y centres, each with the original 86 mm separation. No confidence threshold changes.
PAIRS = (0.,.060,-.060,.120,-.120,.135,-.135)
STILL = (.060,.045,.075,.090,.105,.120,.135)


def propose(b):
    # A rim reaching across x=0 can be hidden by the arm after a large pan.
    # Ask for the shorter alternatives in the original observer's search on that side.
    return 1.4 if b.center[0]<.105 and b.center[1]>0 else -1.4


def compatible(b,other):
    return (other is not None and certified(other) and bins.consistent(b,other)
            and np.linalg.norm(b.center-other.center)<=.004)


class Glimpse(Region):
    def hooks(self,stack):
        super().hooks(stack)
        initial = cam.servo.initial
        self.first_result = None
        self.reference = None
        self.conflict = False
        observe = view.observe

        def observe_bin(*args,**kw):
            result = observe(*args,**kw)
            if self.c.state=='OBSERVE' and result[1][1] in VETO:
                self.conflict = True
            return result

        def start(*args):
            result = initial(*args)
            if self.c.state=='OBSERVE' and self.first_result is None:
                self.first_result = result
            if self.c.state=='SELECT_TARGET' and self.reference is not None:
                obs,items,status = result
                if (obs is None or len(items)!=2 or status!='ready' or
                        np.linalg.norm(obs.item.position-self.reference)>.004):
                    raise Stop('target_stale')
            return result
        stack.enter_context(patch.object(cam.servo,'initial',start))
        stack.enter_context(patch.object(view,'observe',observe_bin))

    def sample_pair(self,b,xy,points,center):
        # Bootstrap only with a fully confirmed detection, never relabel an old fragment.
        offset = center+.043
        t,r,s = self.t,self.r,self.seed
        with view.shift(t,offset):
            packet,(now,status) = view.observe(t,r,s,75)
            if self.conflict or not aligned(packet,offset):
                raise Stop('calibration_or_conflict')
            if status!='clear':
                return 'rim_hidden',None
            if not compatible(b,now):
                raise Stop('bin_disagreement')
            if check(now,self.robot()[0][0])['status']!='continue_checks':
                raise Stop('pair_shoulder')
            i = len(self.tape.detections)
            found,items,reason = cam.servo.initial(t,r,self.model,s,'block')
            if any(v[1] for v in self.tape.detections[i:]):
                raise Stop('retain_unknown')
            if found is None:
                return 'initial_'+reason,None
            if (sorted(o.class_name for o in items)!=sorted(('block',b.name))
                    or not associated(found.item,xy,points)):
                raise Stop('identity_conflict')
        proof = self.pair_check(b,items,center)
        if any(not compatible(b,c) for c in self.candidate_bins):
            raise Stop('bin_disagreement')
        if proof is None:
            return 'unverified',None
        target,_,other = proof
        if not associated(target.item,xy,points):
            raise Stop('identity_conflict')
        self.stack.enter_context(view.shift(t,offset))
        packet,(last,status) = view.observe(t,r,s,75)
        if (not aligned(packet,offset) or status!='clear' or self.conflict or
                not compatible(b,last) or not compatible(other,last)):
            raise Stop('pair_stale')
        updated = replace(last,uncertainty=max(x.uncertainty for x in [b,now,last,*self.candidate_bins]))
        gate = check(updated,self.robot()[0][0])
        self.record('glimpse_check',pair=center,shift=offset,block_x=target.item.position[0],
                    block_y=target.item.position[1],error_mm=1000*np.linalg.norm(target.item.position[:2]-xy),
                    **gate)
        if gate['status']!='continue_checks':
            raise Stop('pair_shoulder')
        self.reference = target.item.position.copy()
        self.extra_view = 2
        return 'confirmed',(packet,(updated,'clear'))

    def sense(self,t,r,s,frame):
        start = len(self.tape.detections)
        result = super().sense(t,r,s,frame)
        packet,(b,status) = result
        if (self.c.state!='OBSERVE' or self.sim!=0 or self.tape.steps or self.looks
                or self.s.latched or self.conflict or self.first_result is None
                or status!='clear' or b is None or not certified(b)):
            return result
        anchor,items,reason = self.first_result
        mode = signature(items,b.name,reason,any(x[1] for x in self.tape.detections[start:]))
        if anchor is not None or not mode:
            return result
        # Preserve the original review's successes, even for uncertain targets.
        tic = perf_counter()
        if reason=='scene' and self.review(t,r,self.model,s,b,items)[0] is not None:
            return result
        if self.conflict or self.s.latched or any(x[1] for x in self.tape.detections[start:]):
            return result
        base = float(t.m.cam_pos[t.top,1])
        if not aligned(packet,base):
            raise Stop('calibration')
        try:
            points = outside(packet,b.center)
        except ValueError as exc:
            raise Stop('invalid_depth') from exc
        xy = witness(*points)
        self.record('glimpse',action=mode,status='request' if xy is not None else 'insufficient',
                    front_n=len(points[0]),top_n=len(points[1]),shift=base)
        if xy is None:
            return result
        if mode=='uncertain':
            block = next(it for it in items if it.class_name=='block')
            if np.linalg.norm(block.position[:2]-xy)>.004:
                raise Stop('identity_conflict')
        self.stack.enter_context(view.shift(t,-base))
        if mode=='uncertain':
            centers = tuple(np.copysign(d,xy[1]) for d in STILL)
        else:
            top,(_,why) = view.observe(t,r,s,0)
            if not aligned(top) or why in VETO:
                raise Stop('calibration_or_conflict')
            self.observed(bin=b)
            self.record('glimpse_turn',angle=propose(b))
            Guided.look(self,self,propose(b),top)
            self.record('glimpse_arrived',angle=self.robot()[0][0],min_mm=self.looks[-1]['min_mm'])
            centers = PAIRS
        state = tuple(x.copy() for x in self.robot()[:3])
        tick = self.tape.steps
        for center in centers:
            code,answer = self.sample_pair(b,xy,points,center)
            self.record('glimpse_pair',pair=center,status=code,wall_ms=1000*(perf_counter()-tic))
            if (self.s.latched or self.tape.steps!=tick or
                    any(not np.array_equal(x,y) for x,y in zip(state,self.robot()[:3]))):
                raise Stop('pair_stale')
            if answer is not None:
                return answer
        raise Stop('glimpse_unverified')


def worker(jobs):
    with patch.object(first.post,'Posture',Glimpse):
        return first.original(jobs)
