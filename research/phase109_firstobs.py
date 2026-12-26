"""Phase 10.9. Apply the early veto at OBSERVE. Record only sensor-side factors for diagnosis."""
from unittest.mock import patch
import cv2
import numpy as np

import phase109_posture as post
import phase109_postpilot as pilot
from phase09_gates_control import Stop,view,motion
from phase09_gates_chain import cam
from phase109_firstgate import check


class First(post.Posture):
    def record(self,kind,**data):
        self.audit.append(dict(kind=kind,tick=self.tape.steps,phase=self.c.state,**data))

    def look(self,a,angle,packet):
        # No accepted bin yet. Retain the unaltered LOOK preview and veto sequence.
        self.record('pending',status='unknown',why=self.views[-1]['why'])
        return super().look(a,angle,packet)

    def sense(self,t,r,s,frame):
        packet,(b,status) = super().sense(t,r,s,frame)
        if self.c.state=='OBSERVE':
            result = check(b if status=='clear' else None,float(self.robot()[0][0]))
            self.record('first',**result)
            self.tape.db.event('event',name='shoulder_check',**result)
            if result['status'] in ('placement_infeasible','start_blocked'):
                raise Stop(result['status'])
        return packet,(b,status)

    def note(self,phase,result,**kw):
        super().note(phase,result,**kw)
        fields = ('offset','cause','visible','limiting','min_mm','angle','orphan','issued','gate','score')
        self.record('decision',action=phase,status=result,**{k:kw[k] for k in fields if k in kw})

    def review(self,t,r,model,s,b,items):
        answer = super().review(t,r,model,s,b,items)
        self.record('review',status=answer[-1],found=int(answer[0] is not None),
                    item_count=len(items),trusted_name=b.name)
        return answer

    def hooks(self,stack):
        super().hooks(stack)
        observe = view.observe
        sample = cam.servo.watch.sample
        initial = cam.servo.initial
        preview = motion.preview

        def bin_read(t,r,seed,i,*args,**kw):
            packet,(b,status) = observe(t,r,seed,i,*args,**kw)
            if self.c.state in ('OBSERVE','SELECT_TARGET'):
                fields = {} if b is None else dict(center_x=b.center[0],center_y=b.center[1],
                    measured_r_mm=500*max(b.outer),coverage=b.coverage,name=b.name,
                    floor_points=b.count,sigma_mm=b.uncertainty*1000)
                self.record('bin',frame=i,shift=t.m.cam_pos[t.top,1],status=status,**fields)
            return packet,(b,status)

        def frames(t,r,model,seed,frame):
            out = sample(t,r,model,seed,frame)
            if self.c.state=='SELECT_TARGET':
                obs,orphan,data,refs,_ = out
                z,camera = data['top']
                shift = t.m.cam_pos[t.top,1]
                self.record('frame',frame=frame,shift=shift,orphan=orphan,item_count=len(obs))
                for n,x in enumerate(obs):
                    item = x.item
                    # Same 5x5 strip and blank-table threshold as phase09_scene_view.observe.
                    strip = cv2.dilate(item.mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
                    y,u = np.nonzero(strip)
                    h = (camera.origin+camera.rays(np.column_stack((u,y)))*refs['top'][y,u,None])[:,2]
                    self.record('object',frame=frame,shift=shift,idx=n,name=item.class_name,
                          status=item.status,confidence=item.confidence,confirmed=int(item.confirmed),
                          pixels=int(item.mask.sum()),strip_px=len(h),high_px=int((h>.05).sum()),
                          max_z_mm=1000*max(h),xy_x=item.position[0],xy_y=item.position[1])
            return out

        def select(t,r,model,seed,name):
            anchor,items,status = initial(t,r,model,seed,name)
            if self.c.state=='SELECT_TARGET':
                self.record('target',shift=t.m.cam_pos[t.top,1],status=status,item_count=len(items),
                            found=int(anchor is not None))
            return anchor,items,status

        def before_turn(p,state,u,log,packet):
            result = preview(p,state,u,log,packet)
            self.record('preview',status=result,limiting=log.get('limiting'),min_mm=log.get('min_mm'),
                        angle=u[-1,0],pan_start=state.q[0])
            return result

        for mod,key,fn in [(view,'observe',bin_read),(cam.servo.watch,'sample',frames),
                           (cam.servo,'initial',select),(motion,'preview',before_turn)]:
            stack.enter_context(patch.object(mod,key,fn))


original = post.worker


def worker(jobs):
    with patch.object(post,'Posture',First):
        return original(jobs)


if __name__=='__main__':
    with patch.object(post,'worker',worker):
        pilot.main(0)
