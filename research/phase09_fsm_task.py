"""9m single-job controller. Plant and judge are separate from the command gate."""
from time import perf_counter
from dataclasses import replace
import numpy as np

from phase09_fsm_core import Machine, Supervisor, Stop, TTL
from phase09_place_task import execute, Judge, Sensors, Tape, bins, arm, ctl, fb, scan
from phase09_withdraw_policy import Integrated
from phase09_withdraw_fusion import fusion, height_veto
import phase09_lift as lift

cam=bins.cam


class Stream(Tape):
    def __init__(self,t,manager):
        super().__init__(t)
        self.manager=manager
        self.sensors=Sensors(t)
        self.applied=None
        self.last_force=np.zeros(2)
        self.load=0.
        self.cost=0.

    def mj_step(self,m,d):
        t=self.t
        if d is not t.d:
            return self.api.mj_step(m,d)
        a=self.manager
        s,c=a.s,a.c
        tic=perf_counter()
        try:
            s.check(c,a.clock,tic)
            s.before(c,d.qpos[t.qa],d.qvel[t.va],d.ctrl[t.ua],d.time)
        except Stop:
            # Legacy loops write ctrl just before dispatch. No integration on veto.
            d.ctrl[t.ua]=self.applied if self.applied is not None else c.robot[2]
            raise
        self.applied=d.ctrl[t.ua].copy()
        self.cost+=perf_counter()-tic
        super().mj_step(m,d)
        tic=perf_counter()
        s.after(d.qpos[t.qa],d.qvel[t.va],d.time,m.opt.timestep)
        force,alarm,load=self.sensors.read(t)
        self.last_force,self.load=force,load
        if self.steps%20==1:
            self.frames[-1].update(fsm=c.state,event=a.events[-1]["event"],reason=c.reason,
                retry=sum(c.retries.values()),epoch=c.epoch,valid=int(bool(c.observation)),
                target=c.target,destination=c.destination,grasp=c.grasp)
        if self.steps%20==0:
            self.frames[-1]["floor_n"]=load
        if alarm or d.warning.number.any() or not np.isfinite([*force,load]).all():
            s.veto("collision" if alarm else "sensor_invalid")
        if max(force)>arm.FORCE_MAX or load>3:
            s.veto("overload")
        if c.state in ("LIFT","VERIFY_HOLD","TRANSPORT","PLACE"):
            if c.state=="TRANSPORT" and s.index==20 and a.inject("loss"):
                force=np.zeros(2)
            reason=ctl.monitor(force,alarm,False,d.qpos[t.qa[5]]-a.jaw)
            if reason:
                s.veto(reason)
        if c.state in ("RETRACT","VERIFY_PLACEMENT","RETURN_HOME") and max(force)>=arm.TOUCH:
            s.veto("sticky")
        if c.state=="RETURN_HOME" and not (.17<load<.34 and d.qpos[t.qa[5]]>=.47):
            s.veto("home_sensor")
        self.cost+=perf_counter()-tic


class Task(Machine):
    def __init__(self,t,r,p,model,seed,fault="none"):
        super().__init__(f"{seed}-{fault}",Supervisor(t.lo,t.hi))
        self.t,self.r,self.p,self.model=t,r,p,model
        self.seed,self.fault=seed,fault
        self.fired=False
        self.guard=Integrated()
        self.tape=Stream(t,self)
        self.plan_rows=[]
        self.rec=dict(seed=seed,shape=("round_bin","square_bin")[seed%2],fault=fault,
             method="B",release="B",floor_mode="depth",physical=0,strict=0,unexpected=0,
             transfer=0,lower=0,opened=0,withdraw=0,vision=0,vetted=0,drop=0,home=0,
             verified=0,collision=0,lift=0,hold=0,qualified=0)
        self.home_trace=[]
        self.jaw=None

    def inject(self,name):
        if self.fault==name and not self.fired:
            self.fired=True
            return True
        return False

    @property
    def sim(self):
        return self.t.d.time

    def robot(self):
        t=self.t
        return (t.d.qpos[t.qa].copy(),t.d.qvel[t.va].copy(),t.d.ctrl[t.ua].copy(),
                t.tcp().copy(),t.d.body("gripper").xquat.copy())

    def go(self,state):
        if self.s.count and self.s.token:
            q,v=self.robot()[:2]
            if self.s.time!=self.sim or not np.array_equal(q,self.s.q) or not np.array_equal(v,self.s.v):
                self.s.veto("changed_state")
        self.enter(state,self.sim)
        self.c.robot=self.robot()

    def again(self,reason):
        self.retry(reason,self.sim)
        self.c.robot=self.robot()

    def observed(self,**values):
        self.c.observation.update(values)
        self.c.stamp=self.sim
        self.c.robot=self.robot()
        self.c.invalidate()

    def authorize(self,u,linear=True):
        self.s.check(self.c,self.clock,perf_counter())
        if self.s.count and self.s.token:
            q,v=self.robot()[:2]
            if self.s.time!=self.sim or not np.array_equal(q,self.s.q) or not np.array_equal(v,self.s.v):
                self.s.veto("changed_state")
        self.s.approve(self.c,u,linear,self.sim,self.robot())

    def prepare(self):
        t,r,p,seed=self.t,self.r,self.p,self.seed
        self.go("OBSERVE")
        while True:
            packet,(b,status)=bins.observe(t,r,seed,self.c.retries["OBSERVE"])
            stamp=self.sim-(.25 if self.inject("stale") else 0.)
            if self.inject("missing"):
                packet=None
            if packet is None:
                self.again("missing_frame")
            elif not 0<=self.sim-stamp<=TTL:
                self.again("expired_frame")
            elif b is None or b.status!="clear":
                self.again("bin_"+status)
            else:
                break
        self.first=b
        self.rec.update(bins.fields(b,status))
        self.observed(bin=b)
        self.go("SELECT_TARGET")
        if self.inject("occluded"):
            capture=t.snapshot
            def screen(*args):
                data,refs=capture(*args)
                z,camera=data["top"]
                y,x=np.indices(z.shape)
                rays=camera.rays(np.c_[x.ravel(),y.ravel()]).reshape(*z.shape,3)
                plane=(.14-camera.origin[2])/rays[:,:,2]
                above=(camera.origin+rays*plane[:,:,None])[:,:,1]>0.
                z[above]=np.minimum(z[above],plane[above])
                return data,refs
            t.snapshot=screen
        try:
            obs,items,status=cam.servo.initial(t,r,self.model,seed,"block")
        finally:
            if self.fault=="occluded":
                del t.snapshot
        if obs is None and status=="scene":
            self.again("uncertain_view")
            obs,items,status=self.guard.review(t,r,self.model,seed,b,items)
        if obs is None or len(items)!=2 or not any(o.class_name==b.name for o in items):
            raise Stop("target_"+status)
        self.c.target=f"{self.c.task}/object/{obs.item.object_id}"
        dest=next(x for x in items if x.class_name==b.name)
        self.c.destination=f"{self.c.task}/bin/{dest.object_id}"
        self.go("ESTIMATE_POSE")
        data,refs=t.snapshot(r,seed,0)
        obs.front_rgb,_=cam.front_color(t,r,data,refs,obs.item.top)
        src=cam.patch(data,refs,obs)
        self.observed(anchor=obs)
        self.go("PLAN_GRASP")
        candidates=cam.geo.proposals(obs)
        self.go("PLAN_APPROACH")
        if self.inject("approach"):
            self.again("route_unavailable")
            newer,others,why=cam.servo.initial(t,r,self.model,seed,"block")
            if newer is None or len(others)!=2 or np.linalg.norm(newer.item.position-obs.item.position)>.004:
                raise Stop("anchor_lost")
            self.observed(anchor=newer)
            candidates=cam.geo.proposals(newer)
            items=others
        u,c,why=cam.route(p,fb.Robot.read(t),items,candidates)
        if u is None:
            raise Stop("approach_"+why)
        self.go("APPROACH")
        self.authorize(u,False)
        if self.inject("cancel"):
            self.c.cancelled=True
        recent=[]
        for cmd in u:
            reason=cam.advance(t,cmd)
            if reason!="ok":
                raise Stop(reason)
            tcp,yaw=cam.geo.pad_pose(t.d,t.pads)
            recent.append(np.linalg.norm(tcp-c.pre)<.005 and abs(cam.geo.wrap(yaw-c.yaw))<np.deg2rad(10))
        if len(recent)<15 or not all(recent[-15:]):
            raise Stop("unsettled")
        return obs,src,c,len(u)

    def grasp_segment(self, stage, goal, z, count, log):
        p = self.p
        angle=arm.angle_for(p,min(.0394,goal.width+.009))
        state=fb.Robot.read(self.t)
        closing=stage=="close"
        u=(arm.closure(p,state.ctrl,goal,"adaptive") if closing else
           arm.path(p,state.ctrl,goal,z,angle,count))
        check=arm.preview(p,state,u,goal,closing)
        if check!="clear":
            raise Stop(stage+"_"+check)
        self.authorize(u,False)
        return lift.old.execute(self.t,u,stage,log)

    def adaptive(self,pre,log):
        """9i adaptive branch with separate dispatch points. Keep the locked 9i file intact."""
        t,rec=self.t,self.rec
        obs,src,c,n=pre
        goal=lift.old.view_target(obs,c.yaw)
        if goal is None:
            raise Stop("width")
        rec.update(pre_frames=n,down=0)
        for stage,z,count in (("approach",.068,32),("lower",.018,40),("close",.018,0)):
            if stage=="lower":
                self.go("REOBSERVE")
                frame=n+len(log)
                fresh,why=cam.frontal(t,self.r,obs,src,t.snapshot(self.r,self.seed,frame),frame)
                if fresh is None:
                    raise Stop("view_"+why)
                new=lift.old.view_target(fresh,c.yaw)
                if new is None or np.linalg.norm(new.xy-goal.xy)>.005:
                    raise Stop("inconsistent")
                goal=new
            self.observed(goal=goal,encoder=t.d.qpos[t.qa])
            if stage!="approach":
                self.go("DESCEND" if stage=="lower" else "GRASP")
            rec.update(width_mm=goal.width*1000,x_est=goal.xy[0],y_est=goal.xy[1],axis_est=goal.yaw)
            result=self.grasp_segment(stage,goal,z,count,log)
            if result!="ok":
                raise Stop(stage+"_"+result)
            if stage=="lower":
                rec["down"]=1
                pos,axis=cam.geo.pad_pose(t.d,t.pads)
                if np.linalg.norm(pos-np.r_[goal.xy,z])>.005 or abs(cam.geo.wrap(axis-goal.yaw))>np.deg2rad(10):
                    raise Stop("residual")
        return "finished"

    def grasp(self,pre):
        rec,t=self.rec,self.t
        start=lift.old.truth(t)  # isolated audit snapshot
        log=[]
        status=self.adaptive(pre,log)
        if status!="finished":
            raise Stop(status)
        self.go("VERIFY_GRASP")
        rec["status"]=status
        lift.old.score(rec,log,start)
        if self.inject("empty"):
            log=[dict(x,left=0.,right=0.,gap_mm=9.) if x["stage"]=="close" else x for x in log]
        if self.inject("unilateral"):
            log=[dict(x,left=0.) for x in log]
        self.c.grasp=lift.gate(status,log,rec["width_mm"],[])
        if self.c.grasp!="bilateral_candidate":
            raise Stop(self.c.grasp)
        self.jaw=t.d.qpos[t.qa[5]]
        self.observed(grasp=self.c.grasp)
        closed=fb.Robot.read(t)
        w=rec["width_mm"]*.001
        target=lift.Target(np.array([rec["x_est"],rec["y_est"]]),rec["axis_est"],w,w)
        u,reason=bins.plan(self.p,closed,target,"E")
        if reason!="clear":
            raise Stop("lift_"+reason)
        self.go("LIFT")
        self.authorize(u[:60])
        score,_=bins.ramp_lift(t,u,"E",self)
        rec.update(score)
        if score["abort"]:
            raise Stop(score["abort"])
        self.go("VERIFY_DESTINATION")
        while True:
            packet,(b,why)=bins.observe(t,self.r,self.seed,401+self.c.retries["VERIFY_DESTINATION"])
            if b is not None and self.inject("moved"):
                b=replace(b,center=b.center+[.020,0.])
            if self.inject("bin_missing"):
                b=None
            if bins.consistent(self.first,b):
                if np.linalg.norm(self.first.center-b.center)>.004:
                    raise Stop("destination_changed")
                break
            self.again("destination_lost")
        self.observed(bin=b)
        return self.first,b,packet,target,closed

    def hold(self,u):
        self.go("VERIFY_HOLD")
        self.observed(force=self.tape.last_force)
        self.authorize(u)

    def transport(self,plan):
        self.go("PLAN_TRANSPORT")
        if self.inject("ik"):
            # Inject loss of the primary solver response, then try a different start.
            self.again("ik_failure")
            create=self.guard.planner
            def alternate(*args):
                planner=create(*args)
                original=planner.ik
                def solve(start,point):
                    planner.ik=original
                    return original((planner.p.lo+planner.p.hi)*.5,point)
                planner.ik=solve
                return planner
            self.guard.planner=alternate
        pl,u,status=plan("B")
        if self.inject("plan"):
            u,status=None,"blocked"
        if u is None and status in ("blocked","envelope","self_table","via_ik"):
            self.again(status)
            pl,u,status=plan("D")
        return pl,u,status

    def inspect(self,inspect):
        self.go("VERIFY_FREE_SPACE")
        info,b=inspect(2)
        if b is None:
            self.again("no_free_patch")
            info,b=inspect(12)
        if b is not None:
            self.c.occupancy="free_patch"
            self.observed(bin=b)
        return info,b

    def follow(self,stage,path):
        state=dict(transfer="TRANSPORT",lower="PLACE",open="RELEASE",withdraw="RETRACT",
                   settle="VERIFY_PLACEMENT")[stage]
        if self.c.state!=state:
            self.go(state)
        if stage in ("lower","settle","withdraw"):
            self.observed(load=self.tape.load)
        self.authorize(path)
        if stage=="transfer" and self.inject("retarget"):
            self.c.invalidate()
        if stage=="withdraw":
            self.s.path_clear(not self.inject("obstacle"))
        if stage=="transfer" and self.inject("timeout"):
            self.s.check(self.c,self.clock,self.clock+61.)

    def support_hold(self,cmd):
        self.observed(load=self.tape.load)
        self.authorize([cmd])

    def support(self,loads):
        self.go("VERIFY_SUPPORT")
        self.observed(load=loads[-1])

    def placement(self,b):
        self.go("VERIFY_PLACEMENT")
        self.bin=b
        self.c.occupancy="pending"

    def confirm(self):
        rec,tape=self.rec,self.tape
        before=[f["floor_n"] for f in tape.frames if f["stage"]=="transfer"]
        after=[f for f in tape.frames if f["stage"]=="settle"]
        if len(after)!=60:
            raise Stop("missing_samples")
        while True:
            load=np.array([f["floor_n"] for f in after])
            if self.inject("noise"):
                load[0]+=1.
            if self.fault=="drift":
                self.fired=True
                load+=np.linspace(0,.11,len(load))
            force=[max(x[k] for x in after) for k in ("left","right")]
            rec.update(fusion(before[-30:],load,rec["vision"],min(x["jaw"] for x in after),force))
            top=1000*(rec.get("vision_z",np.nan)-rec["arr_floor"])+rec["width_mm"]/2
            rec["vetted"]=height_veto(rec["stable"],top)
            if rec["vetted"]:
                self.c.occupancy="one_confirmed"
                self.c.grasp="detached"
                self.observed(placed=rec["vision_z"],delta=rec["delta"])
                return
            self.again("placement_uncertain")
            # Require a new two-second window with the same three-view consistency test.
            obs=[]
            for i in range(3):
                if i:
                    u=np.tile(self.t.d.ctrl[self.t.ua],(30,1))
                    self.follow("settle",u)
                    for _ in range(30):
                        for j in range(20):
                            tape.mj_step(self.t.m,self.t.d)
                        tape.mj_forward(self.t.m,self.t.d)
                x=scan.seated(scan.depths(self.t,self.r,self.seed,30+i),self.bin,rec["width_mm"]*.001)
                if x is not None:
                    obs.append(x)
            rec["vision"]=int(len(obs)==3 and np.linalg.norm(np.ptp(obs,axis=0))<.0015)
            if rec["vision"]:
                rec["vision_z"]=obs[-1][2]
            after=tape.frames[-60:]

    def perform(self,home=False):
        t,r,p=self.t,self.r,self.p
        rec=self.rec
        tic=perf_counter()
        parts=bins.layout(self.seed,rec["shape"])
        if self.fault in ("absent","duplicate","friction"):
            self.fired=True
            if self.fault=="absent":
                parts=parts[1:]
            elif self.fault=="duplicate":
                parts.append(cam.scene.prop("second_block",[.23,.09],0))
            elif self.fault=="friction":
                lift.fixture(t,mu=.025)
        t.configure(self.seed,False)
        t.place(parts)
        t.mj=self.tape
        try:
            pre=self.prepare()
            res=self.grasp(pre)
            self.tape.prefix(rec)
            judge=Judge(t,rec["shape"])
            why=execute(t,r,p,res,rec,judge,self.guard,manager=self)
            rec["placement_end"]=why
            if why not in ("confirmed","uncertain_view"):
                raise Stop(why)
            self.confirm()
            rec["verified"]=1
            if home:
                from phase09_fsm_home import return_home
                self.go("RETURN_HOME")
                return_home(self)
                self.go("CHECK_REMAINING_TASKS")
                self.c.completed.append(self.c.task)
                self.enter("COMPLETE",self.sim,"single_job")
            else:
                self.enter("COMPLETE",self.sim,"regression")
        except Stop as e:
            self.halt(str(e),self.sim)
            if "collision" in str(e):
                rec["collision"]=1
            if "sticky" in str(e):
                rec["recontact"]=1
        finally:
            t.mj=self.tape.api
        # Only here are labels and scores consulted. Never feed these to the state machine.
        if "res" in locals():
            rec["correct"]=bins.score(parts,self.first,"clear")["correct"]
            rec["post_correct"]=bins.score(parts,res[1],"clear")["correct"]
            if judge.records:
                judge.score(t,rec)
        self.c.robot=self.robot()
        rec.update(duration=self.sim,elapsed=perf_counter()-tic,end=self.c.state,
                   reason=self.c.reason,failure=self.failure,triggered=int(self.fired),
                   retries=sum(self.c.retries.values()),extra_ik=int(getattr(self.guard.instance,"extra",False)),
                   v_peak=self.s.peaks[0],a_peak=self.s.peaks[1],monitor_s=self.tape.cost,
                   target=self.c.target,destination=self.c.destination,occupancy=self.c.occupancy,
                   last_q=" ".join(map(str,self.c.robot[0])),last_ctrl=" ".join(map(str,self.c.robot[2])),
                   last_v=" ".join(map(str,self.c.robot[1])),grasp=self.c.grasp)
        return rec,self.tape
