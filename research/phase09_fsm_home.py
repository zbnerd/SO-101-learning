"""Open-hand return via a raised joint waypoint or bidirectional search."""
from time import perf_counter
import numpy as np
from phase09_carry_plan import arm,h,connect,gap,trajectory
from phase09_fsm_core import Stop
from phase09_feedback import Robot,scenes


class Return:
    def __init__(self,pl,b,state):
        self.pl,self.state=pl,state
        self.p=pl.p
        radius=np.linalg.norm(b.outer)/2 if b.name=="square_bin" else max(b.outer)/2
        # Solid filled bin includes the observed seated cube. Keep prior obstacle envelopes.
        self.xyz=pl.centers.copy()
        self.half=pl.sizes.copy()
        self.xyz[0]=np.r_[b.center,b.height/2]
        self.half[0]=[radius+.012,radius+.012,b.height/2]
        self.margin=max(.008+b.uncertainty,pl.pad_margin)
        self.goal=h.HOME.copy()
        self.goal[:5]-=(state.ctrl-state.q)[:5]
        self.goal[5]=state.q[5]

    def clearance(self,q):
        _,c,e,n=self.pl.boxes(q)
        if n:
            return -1.
        return gap(c[:-1],e[:-1],self.xyz,self.half).min()-self.margin

    def edge(self,a,b):
        n=int(np.ceil(max(abs(b-a))/.025))+1
        return all(self.clearance(q)>0 for q in np.linspace(a,b,n+1))

    def check(self,u):
        mj,m,d,_,(qa,ua,lo,hi)=self.p.empty
        state=self.state
        if not np.all((lo<=u)&(u<=hi)) or (arm.rates(state.ctrl,u)>arm.MAX_RATE).any():
            return "range_rate",np.nan
        scenes.reset(mj,m,d,qa,ua,h.sample(0,"empty"))
        va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
        d.qpos[qa],d.qvel[va],d.ctrl[ua]=state.q,state.velocity,state.ctrl
        d.qacc_warmstart[va]=state.warm
        mj.mj_forward(m,d)
        dist=self.clearance(state.q)
        for cmd in u:
            prev=d.ctrl[ua].copy()
            for j in range(20):
                d.ctrl[ua]=prev+(cmd-prev)*(j+1)/20
                mj.mj_step(m,d)
                dist=min(dist,self.clearance(d.qpos[qa]))
                if dist<=0 or d.ncon or d.warning.number.any():
                    return "interference",dist
        return "clear",dist

    def plan(self,seed,method):
        tic=perf_counter()
        a=self.state.q
        if method=="waypoint":
            via=(a+self.goal)*.5
            via[1]=max(via[1]-.20,self.p.lo[1]+.01)
            chain=[via,self.goal]
        else:
            chain=connect(a,self.goal,self.edge,np.random.default_rng(seed),self.p.lo,self.p.hi)
        info=dict(seed=seed,method=method,status="budget")
        u=None
        if chain:
            path=trajectory(self.state,chain)
            path=np.vstack([path,np.tile(path[-1],(21,1))])
            reason,clearance=self.check(path)
            info.update(status=reason,clearance_mm=clearance*1000,seconds=len(path)/30,
                        rad=abs(np.diff(path,axis=0)).sum())
            info.update(zip(("v","a","jerk"),arm.rates(self.state.ctrl,path)))
            if reason=="clear":
                u=path
        info.update(ms=(perf_counter()-tic)*1000)
        return u,info


def return_home(a):
    t=a.t
    state=Robot.read(t)
    if (a.c.occupancy!="one_confirmed" or a.c.grasp!="detached" or
            max(abs(state.velocity))>.02 or state.q[5]<.47 or max(a.tape.last_force)>=arm.TOUCH):
        raise Stop("home_precondition")
    planner=Return(a.guard.instance,a.bin,state)
    paths={}
    for method in ("waypoint","rrt"):
        u,info=planner.plan(a.seed,method)
        a.plan_rows.append(info)
        if u is not None:
            paths[method]=u
    if not paths:
        raise Stop("home_no_path")
    chosen=next(iter(paths))
    u=paths[chosen]
    a.rec.update(home_method=chosen,home_time=len(u)/30)
    a.authorize(u)
    a.tape.stage="home"
    samples=[]
    for i,cmd in enumerate(u):
        prev=t.d.ctrl[t.ua].copy()
        for j in range(20):
            t.d.ctrl[t.ua]=prev+(cmd-prev)*(j+1)/20
            t.mj.mj_step(t.m,t.d)
        t.mj.mj_forward(t.m,t.d)
        error=max(abs(t.d.qpos[t.qa]-h.HOME))
        speed=max(abs(t.d.qvel[t.va]))
        samples.append((error,speed))
        a.home_trace.append(dict(seed=a.seed,step=i+1,sim_s=a.sim,error=error,speed=speed,
               **dict(zip("xyz",t.tcp())),**{f"q{k}":x for k,x in enumerate(t.d.qpos[t.qa])}))
    worst=np.max(samples[-15:],axis=0)
    a.rec.update(home_error=error,home_speed=speed,rest_error=worst[0],rest_speed=worst[1])
    if worst[0]>.01 or worst[1]>.02:
        raise Stop("home_unsettled")
    a.rec["home"]=1
