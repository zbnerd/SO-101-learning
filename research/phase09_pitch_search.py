"""Sensor-only 9v search. No contact authorization here. All returned commands are screened again."""
from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize_scalar

import phase09_gates_chain as chain
from phase09_gates_entry import arc, ORIGINAL
from phase09_gates_chain import arm,cam,bins,fb,lift,MultiStart,state,routes,Classical
from phase09_gates_control import Trial
from phase09_pitch_math import angle,interval,candidates,profile,cost,components


def lifted(p,s,delta,mode):
    q=s.q.copy()
    xyz,yaw=arm.pose(p,q)
    commands=[]
    for f in arm.ramp(60):
        q=arm.solve(p,q,xyz+[0,0,.05*f],yaw,s.q[5],angle(s.q)+delta*profile(f,mode))
        if q is None:
            return None
        commands.append(np.r_[q[:5]+(s.ctrl-s.q)[:5],s.ctrl[5]])
    return np.vstack([commands,np.tile(commands[-1],(60,1))])


class Adaptive(chain.Search):
    sense=Trial.sense
    review=Trial.review

    def configure(self,key):
        self.key=key
        self.label="F" if key in ("G","H") else "H"  # 9s sense only
        self.looks,self.views,self.plans=[],[],[]
        self.extra_view=0
        self.choices,self.waypoints,self.angles=[],[],[]
        self.row,self.log={},[]
        self.forecast=False
        self.level=0
        self.planning=0.
        self.connect("fsm","fsm",None,None,None)

    def optimize(self,p,s,target,jaw,climbing):
        start=s.q if climbing else s.ctrl
        stage="lift" if climbing else "entry"
        x,yaw=arm.pose(p,start)
        origin=angle(start) if climbing else 0.
        goal=(x+[0,0,.05] if climbing else np.r_[target.xy+
              np.sign(np.cos(yaw-target.yaw))*.0014*cam.geo.direction(target.yaw),.068])
        axis=yaw if climbing else target.yaw
        depth=.05 if climbing else .068-target.top
        span=sum(np.linalg.norm(p.m.geom_size[int(g)]) for g in p.pads)+target.width
        cap=interval(p.lo,p.hi,start,origin,depth,span)
        ref=.075 if climbing else .08
        choices=candidates(cap,target.xy,target.width,target.yaw,start[0],self.first.uncertainty,ref)
        base=dict(stage=stage,forecast=int(self.forecast),cap=cap,radius=np.linalg.norm(target.xy),
                  azimuth=np.arctan2(target.xy[1],target.xy[0]),axis=axis,width=target.width,
                  height=target.top,speed=np.linalg.norm(s.velocity),uncertainty=self.first.uncertainty)
        db=self.tape.db
        query=db.event("query",**base,q=start,velocity=s.velocity,goal=goal,origin=origin)
        options=[]
        base_index=len(self.angles)
        cache={}
        def probe(method,d):
            d=float(d)
            record=dict(**base,method=method,delta=d,target=origin+d,chosen=0,rank=None)
            tic=perf_counter()
            if d not in cache:
                cache[d]=arm.solve(p,start,goal,axis,jaw,origin+d)
            q=cache[d]
            if q is None:
                record.update(reason="endpoint_ik",ik=0)
                value=2+abs(d-ref)
            else:
                tcp,a=arm.pose(p,q)
                margin=np.minimum(q-p.lo,p.hi-q)[:5].min()
                residual=np.linalg.norm(tcp-goal)
                record.update(ik=1,reason="endpoint_only",limit=margin,mm=1000*residual,
                              axis_error=abs(cam.geo.wrap(a-axis)),tilt_error=abs(angle(q)-origin-d),roll=q[4])
                value=d+abs(d-ref)*.15+.002/(margin+.005)
                options.append((value,d,record))
            record["ms"]=(perf_counter()-tic)*1000
            self.angles.append(record)
            return value

        if cap>0:
            for method,ds in choices.items():
                vals=[probe(method,d) for d in ds]
                if method=="coarse":
                    d=ds[np.argmin(vals)]
                    for k in range(1,4):
                        lower=d-cap/3/2**k
                        if probe("fine",lower)<1:
                            d=lower
            minimize_scalar(lambda d:probe("numeric",d),bounds=(0,cap),method="bounded",
                            options=dict(maxiter=7,xatol=.002))
        tested=set()
        passing=[]
        for _,d,row in sorted(options,key=lambda item:item[0]):
            if d in tested or len(tested)>=5 or len(passing)>=2:
                continue
            tested.add(d)
            modes=["linear","quintic"] if climbing else ["entry"]
            for i,mode in enumerate(modes):
                rec=row if not i else dict(row,chosen=0,rank=None)
                if i:
                    self.angles.append(rec)
                rec["profile"]=mode
                tic=perf_counter()
                u=(lifted(p,s,d,mode) if climbing else arc(p,start,target,.068,jaw,32,d))
                why=arm.preview(p,s,u,target,climbing)
                rec.update(reason=why,path_ms=1000*(perf_counter()-tic))
                if why!="clear":
                    continue
                q=cache[d]
                arm.pose(p,q)
                jac=np.zeros((6,p.m.nv))
                p.mj.mj_jac(p.m,p.d,jac[:3],jac[3:],goal,p.m.body("gripper").id)
                dofs=p.m.jnt_dofadr[p.m.actuator_trnid[p.empty[-1][1],0]][:5]
                sigma=np.linalg.svd(jac[:,dofs],compute_uv=False).min()
                limit=np.minimum(u-p.lo,p.hi-u)[:,:5].min()
                rates=arm.rates(s.ctrl,u)
                gap=min(p.mj.mj_geomDistance(p.m,p.d,int(g),p.m.geom("table").id,.2,None) for g in p.pads)
                residual=max(rec["mm"]/.5,rec["axis_error"]*.07/.0005,rec["tilt_error"]/.005)
                terms=components(residual,limit,sigma,gap,abs(np.diff(np.vstack([s.ctrl,u]),axis=0)).sum(),
                                 max(rates/arm.MAX_RATE),len(u)/30,d/cap)
                rec.update(sigma=sigma,path_limit=limit,table_mm=gap*1000,cost=cost(terms),
                           v=rates[0],a=rates[1],jerk=rates[2],**{"cost_"+k:v for k,v in terms.items()})
                passing.append((rec["cost"],rec,u))
        passing.sort(key=lambda e:e[0])
        for rank,(_,rec,_) in enumerate(passing):
            rec.update(rank=rank,chosen=int(rank==0))
        for rec in self.angles[base_index:]:
            status=("chosen" if rec["chosen"] else "feasible" if rec["reason"]=="clear"
                    else "unseen" if rec["reason"]=="endpoint_only" else "rejected")
            db.event("candidate",query,status=status,**rec)
        return passing[0][2] if passing else None

    def entry(self,p,start,target,z,jaw,frames,bias=.0014):
        u=ORIGINAL(p,start,target,z,jaw,frames,bias)
        if u is not None or z!=.068 or frames!=32 or self.key in ("A","G","L"):
            return u
        self.level=max(1,self.level)
        if self.key=="B":
            return arc(p,start,target,z,jaw,frames,.08)
        current=state(p,start) if self.forecast else fb.Robot.read(self.t)
        return self.optimize(p,current,target,jaw,False)

    def climb(self,p,s,target,mode):
        u,why=chain.original_lift(p,s,target,mode)
        if why!="ik" or self.key in ("A","G","P"):
            return u,why
        self.level=max(1,self.level)
        if self.key=="B":
            u=lifted(p,s,.075,"linear")
        else:
            u=self.optimize(p,s,target,s.q[5],True)
        return u,arm.preview(p,s,u,target,True)

    def rank(self,p,s,items,cs):
        tic=perf_counter()
        self.forecast=True
        try:
            if self.key!="E":
                self.level=2
                baseline=routes.route(p,s,items,deepcopy(cs))
                if baseline[0] is not None:
                    c=baseline[1]
                    target=lift.old.view_target(self.last_obs,c.yaw)
                    if target is not None:
                        q=c.q
                        jaw=arm.angle_for(p,min(.0394,target.width+.009))
                        for z,n in ((.068,32),(.018,40),(.018,0)):
                            u=self.entry(p,q,target,z,jaw,n) if n else arm.closure(p,q,target,"adaptive")
                            if u is None or (arm.rates(q,u)>arm.MAX_RATE).any():
                                break
                            q=u[-1]
                        else:
                            closed=state(p,q)
                            u,status=self.climb(p,closed,target,"E")
                            if status=="clear":
                                pl=MultiStart(p,state(p,u[-1]),closed,target,self.first,[])
                                path,why,z=pl.waypoints("B",0,0)
                                self.tape.db.event("motion",name="transport_preview",waypoints=path,reason=why)
                                if path is not None:
                                    if self.key=="D":
                                        return baseline
                                    self.level=3
                                    if all(pl.edge(a,b) for a,b in zip([u[-1],*path],path)):
                                        return baseline
                if self.key=="D":
                    return None,None,"transfer_unverified"
            self.level=4
            return super().rank(p,s,items,cs)
        finally:
            self.forecast=False
            self.planning+=perf_counter()-tic

    def prepare(self):
        with ExitStack() as self.stack:
            self.stack.enter_context(patch.object(bins,"observe",self.sense))
            if self.key in ("G","H"):
                self.primary=self.guard.review
                self.guard.review=self.review
            if self.key in ("D","E","F"):
                return super().prepare()
            return Classical.prepare(self)

    def hooks(self,stack):
        for mod,name,fn in ((chain,"approach",self.entry),(chain,"climb",self.climb),
                            (arm,"path",self.entry),(bins,"plan",self.climb)):
            stack.enter_context(patch.object(mod,name,fn))
