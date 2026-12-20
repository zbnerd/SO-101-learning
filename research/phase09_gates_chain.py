"""Sensor-only geometric lookahead. Nothing in a forecast changes the live object state."""
from pathlib import Path
from dataclasses import replace
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch
import json
import numpy as np
import torch
from scipy.optimize import least_squares

from phase09_gates_ledger import episode,Capture,ROOT,space,bench,filehash
from phase09_gates_probe import h,fixtures,layout,parallel,rig
from phase09_gates_entry import arc,ORIGINAL
from phase09_pair_roll import Classical,measure,pack
from phase09_fsm_task import lift,fb,arm,cam,bins,Stop
from phase09_withdraw_policy import MultiStart
from phase09_fsm_home import Return
import phase09_place_motion as place
import phase09_routes as routes
import phase09_jaw as jaw


def state(p,q):
    tcp,_=arm.pose(p,q)
    return fb.Robot(q.copy(),np.zeros(6),q.copy(),np.zeros(6),tcp.copy())


def climb(p,s,target,mode):
    u,status=original_lift(p,s,target,mode)
    if status!="ik":
        return u,status
    # Preserve the live servo offset. Only vary the commanded tilt over the 50 mm climb.
    q=s.q.copy()
    xyz,yaw=arm.pose(p,q)
    tilt=np.pi/2-sum(q[1:4])
    commands=[]
    for f in arm.ramp(60):
        q=arm.solve(p,q,xyz+[0,0,.05*f],yaw,s.q[5],tilt+.075*f)
        if q is None:
            return None,"ik"
        commands.append(np.r_[q[:5]+(s.ctrl-s.q)[:5],s.ctrl[5]])
    u=np.vstack([commands,np.tile(commands[-1],(60,1))])
    return u,arm.preview(p,s,u,target,closing=True)


original_lift=bins.plan


def approach(p,start,target,z,jaw,frames,bias=.0014):
    u=ORIGINAL(p,start,target,z,jaw,frames,bias)
    if u is None and z==.068 and frames==32:
        return arc(p,start,target,z,jaw,frames,.08)
    return u


@contextmanager
def solvers(db):
    # Reuse the exact SciPy result. Instrumentation must not perform additional FK on the plant.
    def probe(fun,x,*args,**kw):
        closure={k:c.cell_contents for k,c in zip(fun.__code__.co_freevars,fun.__closure__ or ())
                 if k in ("xyz","yaw","tilt","jaw")}
        tic=perf_counter()
        out=least_squares(fun,x,*args,**kw)
        dt=perf_counter()-tic
        sig=np.linalg.svd(out.jac,compute_uv=False)
        lo,hi=kw["bounds"]
        db.event("ik",target=closure,initial=x,solver="scipy.trf",budget=kw.get("max_nfev"),calls=out.nfev,
             solution=out.x,delta=out.fun,singular=sig,condition=sig[0]/max(1.e-14,sig[-1]),
             margin=min(np.minimum(out.x-lo,hi-out.x)),manip=np.prod(sig),s=dt,
             admitted=bool(np.linalg.norm(out.fun[:3])<=.0005 and abs(out.fun[3:]).max()<=.0005))
        return out
    with patch.object(jaw,"least_squares",probe),patch.object(cam.geo,"least_squares",probe):
        yield


def estimate(p,b,c,target,seq,plans):
    """Predicted waypoints, no dynamic attachment. Only actual sensors authorize a later lift."""
    stage=seq.update
    segments=plans.append
    q=c.q
    angle=arm.angle_for(p,min(.0394,target.width+.009))
    for name,z,n in (("approach",.068,32),("lower",.018,40),("close",.018,0)):
        u=approach(p,q,target,z,angle,n) if n else arm.closure(p,q,target,"adaptive")
        if u is None:
            return name+"_ik"
        segments(u)
        if (arm.rates(q,u)>arm.MAX_RATE).any():
            return name+"_rate"
        q=u[-1]
    stage(T1=1)
    closed=state(p,q)
    u,status=climb(p,closed,target,"E")
    if status!="clear":
        return "lift_"+status
    stage(lift=1)
    segments(u)
    lifted=state(p,u[-1])
    pl=MultiStart(p,lifted,closed,target,b,[])
    initial=pl.yaw
    # Shadow terminal directions. A different payload rotation is never authorized by this loop.
    trials=[]
    for yaw in (0.,-.035,.035,-.07,.07,np.pi/2):
        pl.yaw=initial+yaw
        way,why,z=pl.waypoints("B",0,0)
        trials.append(dict(yaw=yaw,ik=int(way is not None),goal_mm=pl.inspect(way[-1])[1]*1000 if way else None))
    pl.yaw=initial
    stage(wrist=trials)
    failure="transport"
    for offset in (0.,-.008,.008):
        pl.goal_xy=b.center-(pl.boxes(lifted.q)[1][-1]-pl.tcp)[:2]+[offset,0]
        info,u,pts=pl.generate("B",0)
        seq.setdefault("place_options",[]).append(dict(offset=offset,path=info))
        if not info["planned"]:
            failure="carry_"+info["status"]
            continue
        stage(T2=1,offset=offset,margin_mm=info.get("clear_mm"))
        arrivals=state(p,u[-1])
        end=np.r_[b.center+[offset,0],b.floor+.0183]
        down=place.descent(p,arrivals,end)
        why,m=place.check(pl,b,arrivals,down,"lower")
        seq["place_options"][-1]["lower"]=why
        if why!="clear":
            failure="place_"+why
            continue
        before=state(p,down[-1])
        opened=place.opening(p,before,"B")
        why,_=place.check(pl,b,before,opened,"open")
        if why!="clear":
            failure="release_"+why
            continue
        exit_state=state(p,opened[-1])
        ret=place.retract(p,exit_state.q)
        why,_=place.check(pl,b,exit_state,ret,"withdraw")
        if why!="clear":
            failure="retract_"+why
            continue
        stage(T3=1)
        home=Return(pl,b,state(p,ret[-1]))
        via=(ret[-1]+home.goal)/2
        via[1]=max(via[1]-.20,p.lo[1]+.01)
        if not (home.edge(ret[-1],via) and home.edge(via,home.goal)):
            failure="home_edge"
            continue
        from phase09_carry_plan import trajectory
        chain=[u,down,opened,ret,trajectory(home.state,[via,home.goal])]
        plans.extend(chain)
        stage(T4=1)
        return "geometric"
    return failure


class Search(Classical):
    def rank(self,p,s,items,cs):
        db=self.tape.db
        record=db.event("query",target=self.c.target,start=s.q,observed_bin=self.first.center,
                        goal="HOME",tolerance=[.0005,.005,.0005/.07])
        # FSM invalidates previous observations on state transitions. Use the same proposal input.
        obs=self.last_obs
        chosen=[]
        for i,c in enumerate(cs):
            start=perf_counter()
            view=dict(seed=self.seed,rank=i,track=c.track,width=c.width,yaw=c.yaw,score=c.score,pre=c.pre,
                      T1=0,lift=0,T2=0,T3=0,T4=0,reason=c.reason)
            plans=[]
            target=lift.old.view_target(obs,c.yaw)
            if c.reason=="ready" and target is not None:
                if not cam.geo.solve_pose(p,c):
                    view["reason"]="pre_ik"
                else:
                    view.update(roll=c.q[4],q=c.q,axis=arm.pose(p,c.q)[1])
                    if any(abs(cam.geo.wrap(c.yaw-x[0].yaw))<.01 for x in chosen):
                        # All offsets share the same re-centred target but not the same pre-pose.
                        view["centered"]=1
                    view["reason"]=estimate(p,self.first,c,target,view,plans)
                    if view["T4"]:
                        chosen.append((c,view))
            elif c.reason=="ready":
                view["reason"]="width"
            if plans:
                cmd=np.vstack(plans)
                xyz=np.stack([arm.pose(p,q)[0] for q in cmd])
                view["motion"]=db.arrays("plans","candidate"+str(i),q=cmd,tcp=xyz)
                view["travel"]=float(np.abs(np.diff(cmd,axis=0)).sum())
                view["time"]=len(cmd)/30
                view["cost"]=view["time"]+.1*view["travel"]-c.score
                for j,point in enumerate(xyz[::5]):
                    self.waypoints.append(dict(seed=self.seed,rank=i,step=j*5,x=point[0],y=point[1],z=point[2]))
            view.update(ms=(perf_counter()-start)*1000,selected=0)
            db.event("candidate",record,status="feasible" if view["T4"] else "rejected",
                     contacts=c.contacts,approach=c.approach,sigma=c.sigma_mm,**view)
            self.choices.append(view)
        for c,v in sorted(chosen,key=lambda item:item[1]["cost"]):
            audit=[]
            u,pick,reason=routes.route(p,s,items,[c],audit=audit)
            db.event("motion",record,rank=v['rank'],report=audit,status=reason)
            if u is not None:
                v.update(selected=1,T5=1)
                db.event("event",record,selected=v["rank"],offset=v["offset"])
                return u,pick,reason
            v["reason"]="entry_"+reason
        return None,None,"tamp_unverified"

    def prepare(self):
        generate=cam.geo.proposals
        def observe(obs):
            self.last_obs=obs
            return generate(obs)
        with patch.object(cam.geo,"proposals",observe),patch.object(cam,"route",self.rank):
            return super().prepare()


def worker(idx):
    torch.set_num_threads(1)
    trials,events,options,poses,stats=[],[],[],[],[]
    with rig() as args:
        chosen=[r for r in fixtures() if r["reason"]=="approach_ik" or r["seed"] in
                ("3802026","3802027","3803028","3801000","3801001")]
        for row in chosen[idx::3]:
            s=int(row["seed"])
            space(ROOT)
            db=episode("chain",s,row["scene"],"regression","T5")
            db.meta.update(source_chain=filehash(Path(__file__)))
            a=Search(*args,s)
            a.connect("fsm","fsm",None,None,None)
            a.row,a.log,a.choices,a.waypoints={},[],[],[]
            a.tape=Capture(args[0],a,db)
            with solvers(db),a.tape.observe(),patch.object(arm,"path",approach),patch.object(bins,"plan",climb):
                trial,ev=measure(a,layout(row),row["group"],"T5")
            db.event("evaluation",channel="labels",executed_rank=next((v["rank"] for v in a.choices if v["selected"] and trial["steps"]),None),
                     grasp=trial["gate"] if trial["issued"] else None,success=trial["complete"])
            m=a.tape.export(trial,ev)
            info=bench(db.dst)
            stats.append(dict(**info,sha=filehash(db.dst/"manifest.json"),steps=m["physics"],frames=m["frames"]))
            trials.append(trial)
            events.extend(ev)
            for entry in a.choices:
                options.append({k:(json.dumps(v.tolist()) if isinstance(v,np.ndarray) else v)
                    for k,v in entry.items() if k not in ("place_options","wrist")})
            poses.extend(a.waypoints)
        if idx==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,mode="sensor")))
    return trials,events,options,poses,stats


if __name__=="__main__":
    parallel(worker,("trials","events","options","poses","sizes"))
    pack()
