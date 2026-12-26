"""One supervised LOOK and the original two-camera confirmation on an unresolved occlusion."""
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch
import numpy as np

from phase09_gates_control import Stop, VETO, aligned, view, cam
from phase10_zone_control import Guided
from phase109_firstgate import check
from phase109_shell import certified
import phase109_firstobs as first

# Y centres in metres. The unmodified confirmation uses +/-43 mm around each centre.
CENTERS = (-.13,-.105,0.,.105,.13)


def eligible(items,bin_name,unknown):
    return (not unknown and sorted(x.class_name for x in items)==sorted(('block',bin_name))
            and all(x.status in ('visible','occluded') for x in items)
            and any(x.status=='occluded' for x in items))


def goal(b):
    # Positive pan moves the HOME arm toward -Y, away from a bin in +Y.
    return .7 if b.center[1]>=0 else -.7


class Joint(first.First):
    def hooks(self,stack):
        super().hooks(stack)
        sample = cam.servo.watch.sample
        observe = view.observe
        self.pair = None
        self.candidate_bins = []

        def image(t,r,model,seed,frame):
            answer = sample(t,r,model,seed,frame)
            if self.c.state=='OBSERVE':
                obs,orphan,data,_,_ = answer
                fields = {}
                for x in obs:
                    k = 'cube' if x.item.class_name=='block' else 'other'
                    fields.update({k:x.item.status,k+'_conf':x.item.confidence,
                            k+'_x':x.item.position[0],k+'_y':x.item.position[1],
                            k+'_confirmed':int(x.item.confirmed)})
                self.record('evidence',pair=self.pair,frame=frame,shift=data['top'][1].origin[1],
                            orphan=orphan,item_count=len(obs),**fields)
            return answer

        def rim(t,r,seed,frame,*args,**kw):
            answer = observe(t,r,seed,frame,*args,**kw)
            if self.pair is not None:
                b,status = answer[1]
                if status in VETO:
                    raise Stop('bin_'+status)
                if status=='clear' and b is not None:
                    self.candidate_bins.append(b)
            return answer

        stack.enter_context(patch.object(cam.servo.watch,'sample',image))
        stack.enter_context(patch.object(view,'observe',rim))

    def pair_check(self,b,items,center):
        start = len(self.tape.detections)
        self.pair = center
        self.candidate_bins = []
        try:
            with view.shift(self.t,center):
                proof = self.confirm_auxiliary_views(self.t,self.r,self.model,self.seed,b,items,'target_identity')
        finally:
            self.pair = None
        seen = self.tape.detections[start:]
        if any(z[1] for z in seen):
            raise Stop('retain_unknown')
        if proof is None:
            return None
        assert len(seen)==10 and len(self.candidate_bins)==2
        if not all(certified(x) for x in self.candidate_bins):
            return None
        for x in self.candidate_bins:
            if check(x,self.robot()[0][0])['status']!='continue_checks':
                raise Stop('pair_shoulder')
        return proof

    def sense(self,t,r,s,frame):
        result = super().sense(t,r,s,frame)
        packet,(b,status) = result
        if (self.c.state!='OBSERVE' or status!='clear' or b is None or not certified(b)
                or self.tape.steps or self.looks or self.s.latched):
            return result
        start = len(self.tape.detections)
        anchor,items,reason = cam.servo.initial(t,r,self.model,s,'block')
        if anchor is not None or reason!='scene':
            return result
        if not eligible(items,b.name,any(x[1] for x in self.tape.detections[start:])):
            return result
        # First exhaust the original review. Never preempt a successful fallback.
        if self.review(t,r,self.model,s,b,items)[0] is not None:
            return result
        if any(x[1] for x in self.tape.detections[start:]) or self.s.latched:
            return result
        tic = perf_counter()
        base = float(t.m.cam_pos[t.top,1])
        self.stack.enter_context(view.shift(t,-base))
        top,(_,why) = view.observe(t,r,s,0)
        if not aligned(top) or why in VETO:
            raise Stop('calibration_or_conflict')
        self.observed(bin=b)
        self.record('request',angle=goal(b),shift=base,status=reason)
        Guided.look(self,self,goal(b),top)
        self.record('arrived',angle=self.robot()[0][0],min_mm=self.looks[-1]['min_mm'])
        for center in CENTERS:
            proof = self.pair_check(b,items,center)
            self.record('pair',pair=center,status='confirmed' if proof else 'unverified',
                        wall_ms=1000*(perf_counter()-tic))
            if proof is None:
                continue
            # Leave the selected camera active for the original SELECT_TARGET and control chain.
            target,_,other = proof
            offset = center+.043
            self.stack.enter_context(view.shift(t,offset))
            fresh,(new,why) = view.observe(t,r,s,75)
            if (not aligned(fresh,offset) or why!='clear' or new is None or not certified(new)
                    or np.linalg.norm(new.center-other.center)>.004):
                raise Stop('pair_stale')
            updated = replace(new,uncertainty=max(x.uncertainty for x in [b,new,*self.candidate_bins]))
            gate = check(updated,self.robot()[0][0])
            self.record('recheck',shift=offset,block_x=target.item.position[0],
                        block_y=target.item.position[1],**gate)
            if gate['status']!='continue_checks':
                raise Stop('pair_shoulder')
            self.extra_view = 2
            return fresh,(updated,'clear')
        raise Stop('pair_unverified')


def worker(jobs):
    # Diagnostic scenes first within a shard, without changing the assignment or controller.
    jobs = sorted(jobs,key=lambda job:job[0]['seed'] not in (5943002,5943004))
    with patch.object(first.post,'Posture',Joint):
        return first.original(jobs)


if __name__=='__main__':
    with patch.object(first.post,'worker',worker):
        first.pilot.main(0)
