"""9k. Hold in live scene. All horizontal probes run only on independent copies."""
import numpy as np
from phase09_lift import h, fb
import phase09_carry_bin as bins
import phase09_carry_world as world
from phase09_carry_plan import Planner, proxy_cost
from phase09_carry_stability import rig


def boxes(packet,b):
    # Rim side returns already covered by the conservative bin volume.
    return [(xy,half,z) for xy,half,z in bins.obstacles(packet)
            if z>b.height+.003 or np.any(abs(xy-b.center)+half>b.outer.max()*.78)]


def pilot():
    rows=[]
    with rig() as (t,r,p,model):
        template=world.model_with_walls(t.mj)
        done=set()
        for seed in range(2531000,2531008):
            kind=("round_bin","square_bin")[seed%2]
            row,result=bins.session(t,r,p,model,seed,kind,"E")
            rows.append(row)
            print(seed,kind,row["reason"],row["status"],row.get("post_reason"),flush=True)
            if not result or kind in done:
                continue
            done.add(kind)
            first,b,packet,target,closed=result
            for case in ("clear","high"):
                other=world.branch(t,template,case,kind,seed)
                with other.mj.Renderer(other.m,height=192,width=256) as rr:
                    data,(b,reason)=bins.observe(other,rr,seed,410)
                print(case,reason,flush=True)
                if not bins.consistent(first,b):
                    continue
                state=fb.Robot.read(other)
                pl=Planner(p,state,closed,target,b,boxes(data,b))
                print("diag",state.q,pl.below,pl.tcp,pl.goal_xy,pl.obstacles,pl.inspect(state.q)[1:3],flush=True)
                for m,n in [('A',0),('B',0),('C',0),('D',0),('B',50),('B',70),('B',90),('B',110)]:
                    a,u,pts=pl.generate(m,seed,n)
                    print("cost",a,flush=True)
                    if u is not None and n==0 and m in ("A","B"):
                        print("preflight",verify(other,u,pts,{},True)[0],flush=True)
    h.write("pilot.csv",rows)


def labels(t):
    m=t.m
    names=[]
    for g,body in enumerate(m.geom_bodyid):
        name=m.body(body).name
        if g in t.pads:
            names.append("pad")
        elif m.body_rootid[body]==m.body("base").id:
            names.append("arm")
        elif name=="block":
            names.append("payload")
        elif name in ("square_bin","round_bin"):
            names.append("bin")
        elif m.geom(g).name=="table":
            names.append("table")
        else:
            names.append("obstacle")
    return names


def category(a,b):
    if a==b=="payload" or {a,b}=={"pad","payload"}:
        return ""
    if "payload" in (a,b):
        return "payload_"+(b if a=="payload" else a)
    if a in ("arm","pad") and b in ("arm","pad"):
        return "self"
    if a in ("arm","pad") or b in ("arm","pad"):
        return "robot_"+(b if a in ("arm","pad") else a)
    return ""


def verify(source,commands,points,identity,record=False):
    """Physical counterfactual, including rejected reference paths. Labels cannot stop control."""
    from copy import copy
    from phase09_lift import audit, ctl, old
    from time import perf_counter
    tic=perf_counter()
    t=copy(source)
    d=t.d=copy(source.d)
    m=t.m
    initial=audit.relative(d)
    jaw=d.qpos[t.qa[5]]
    assert np.all(commands[:,5]==d.ctrl[t.ua[5]])
    cube=d.body("block")
    mass=m.body("block").mass[0]
    idx=m.jnt_dofadr[m.joint("block_free").id]
    labels_by_id=labels(t)
    collision=set()
    trace,snapshots=[],[]
    slip=turn=peak=max_acc=torque=0.
    lost=False
    stop=""
    dt=m.opt.timestep
    steps=h.obj.SUBSTEPS
    n=0
    for frame,cmd in enumerate(commands):
        prev=d.ctrl[t.ua].copy()
        for j in range(steps):
            d.ctrl[t.ua]=prev+(cmd-prev)*((j+1)/steps)
            t.mj.mj_step(m,d)
            f,alarm,_=old.sensed(t,True)
            stop=ctl.monitor(f,alarm,d.warning.number.any(),d.qpos[t.qa[5]]-jaw)
            # Post-hoc labels use the solved, pre-integration contact data.
            for a,b in d.contact.geom:
                event=category(labels_by_id[a],labels_by_id[b])
                if event:
                    collision.add(event)
            r,R,_=audit.relative(d)
            slip=max(slip,1000*np.linalg.norm(r-initial[0]))
            turn=max(turn,audit.angle(initial[1],R))
            lost|=min(f)<ctl.arm.TOUCH
            peak=max(peak,max(f))
            acc=d.qacc[idx:idx+2]
            max_acc=max(max_acc,np.linalg.norm(acc))
            torque=max(torque,np.linalg.norm(np.cross(cube.xpos-t.tcp(),mass*np.r_[acc,0.])))
            n+=1
            if stop:
                break
        t.mj.mj_forward(m,d)
        if record:
            trace.append(dict(**identity,frame=frame,seconds=n*dt,**{f"q{i}":v for i,v in enumerate(cmd)},
                     **dict(zip(("x","y","z","cx","cy","cz","lx","ly","lz","hx","hy","hz","gap"),points[frame])),
                     **dict(zip(("actual_x","actual_y","actual_z"),t.tcp())),
                     left=f[0],right=f[1],slip_mm=slip,deg=turn,contact="+".join(sorted(collision))))
            snapshots.append(d.qpos.copy())
        if stop:
            break
    err=1000*np.linalg.norm(t.tcp()-points[-1][:3])
    return dict(checked=1,physical_ok=int(not collision and not lost and not stop and
        slip<=2 and turn<=5 and err<=5),collision=int(bool(collision)),
        contact="+".join(sorted(collision)),stop=stop,slip_mm=slip,turn_deg=turn,peak_n=peak,
        lost=int(lost),tcp_mm=err,substeps=n,max_axy=max_acc,force_xy_n=mass*max_acc,
        moment_nm=torque,seconds=n*dt,physics_ms=1000*(perf_counter()-tic)),trace,snapshots


def workspace(p):
    from phase09_lift import arm
    rng=np.random.default_rng(2530000)
    out=[]
    for q in rng.uniform(p.lo,p.hi,(4000,6)):
        q[5]=.29
        x,_=arm.pose(p,q)
        if not p.d.ncon and 0<x[0] and 0<x[2]<.35:
            out.append(dict(x=x[0],y=x[1],z=x[2],tilt=np.pi/2-sum(q[1:4])))
    h.write("workspace.csv",out)


def compare(t,template,p,result,seed,kind,case,save_video,traces,obstacles,measurements):
    from phase09_carry_view import movie
    first,b,packet,target,closed=result
    sim=world.branch(t,template,case,kind,seed)
    with sim.mj.Renderer(sim.m,height=192,width=256) as rr:
        packet,(b,reason)=bins.observe(sim,rr,seed,410)
    ok=bins.consistent(first,b)
    row=dict(seed=seed,kind=kind,case=case)
    actual=sim.m.body(kind).pos.copy() # scoring only
    obs=dict(**row,**bins.fields(b,reason),consistent=int(ok),tx=actual[0],ty=actual[1])
    if b is not None:
        obs.update(delta_mm=np.linalg.norm(b.center-first.center)*1000,
                   error_mm=np.linalg.norm(b.center-actual[:2])*1000)
    measurements.append(obs)
    if not ok:
        return [dict(**row,method=k,rise=0,planned=0,checked=0,status="view_"+reason)
                for k in "ABCD"],False
    state=fb.Robot.read(sim)
    pl=Planner(p,state,closed,target,b,boxes(packet,b))
    for i,(c,e) in enumerate(zip(pl.centers,pl.sizes)):
        obstacles.append(dict(**row,index=i,x=c[0],y=c[1],z=c[2],rx=e[0],ry=e[1],rz=e[2]))
    plans=[]
    films=[]
    fixed=[("B",mm) for mm in (50,70,90,110)] if case=="clear" else []
    for method,rise in [(m,0) for m in "ABCD"]+fixed:
        rec,u,points=pl.generate(method,seed,rise)
        entry=dict(**row,**rec,checked=0,below=pl.below,highest=pl.z_safe-pl.below)
        plans.append(entry)
        if u is None or rise:
            continue
        entry.update(proxy_cost(pl,u))
        metrics,trace,states=verify(sim,u,points,dict(**row,method=method),True)
        entry.update(metrics)
        traces.extend(trace)
        films.append((entry,points,trace,states))
    if save_video and films and films[0][0]["method"]=="A":
        for alt in films[1:]:
            if alt[0]["planned"] and alt[0]["physical_ok"] and not films[0][0]["planned"]:
                movie(sim,[films[0],alt])
                return plans,True
    return plans,False


def run(split,count,start,stress,shard=None):
    import json
    sessions,plans,views,trace,geometry,controls=[],[],[],[],[],[]
    grids=[]
    video=False
    tested=0
    with rig() as (t,r,p,model):
        template=world.model_with_walls(t.mj)
        for i in range(count):
            seed=start+i
            kind=("round_bin","square_bin")[i%2]
            if i<10 and shard in (None,0):
                for case in ("empty","occupied","absent","partial","full","multiple","arm","changed"):
                    controls.append(bins.challenge(t,r,seed,kind,case,grids if i<2 else None))
            row,result=bins.session(t,r,p,model,seed,kind,"E")
            sessions.append(row)
            if result:
                initial=t.d.qpos.copy()
                for case in world.CASES if tested<stress else ("clear",):
                    batch,filmed=compare(t,template,p,result,seed,kind,case,
                        shard is None and not video and case in ("high","blocked","left","right","over"),trace,geometry,views)
                    plans.extend(batch)
                    video|=filmed
                    print(seed,case,[(a["status"],a.get("physical_ok")) for a in batch[:4]],flush=True)
                np.testing.assert_array_equal(initial,t.d.qpos)
                tested+=1
            print(seed,row["status"],row.get("post_reason"),flush=True)
        if shard is not None:
            return sessions,plans,views,trace,geometry,controls,grids,t.mj.__version__,t.m.opt.timestep
        workspace(p)
        h.write("grid.csv",grids)
        for name,rows in zip(("sessions","paths","views","path_trace","geometry","controls"),
                             (sessions,plans,views,trace,geometry,controls)):
            if rows:
                h.write(name+".csv",rows)
        (h.OUT/"run.json").write_text(json.dumps(dict(split=split,count=count,first=start,
            stress=stress,eligible=tested,movie=video,mujoco=t.mj.__version__,dt=t.m.opt.timestep,
            methods="ABCD",scenario=list(world.CASES),budget=64,live_transport=False),indent=2))


def _batch(index):
    return run("test",10,2551000+10*index,1,index)


def test():
    """Independent seeds partitioned across CPU workers. One stress fixture per ten seeds."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import json
    import os
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","LP_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:
        batches=list(pool.map(_batch,range(3)))
    sizes={}
    for i,name in enumerate(("sessions","paths","views","path_trace","geometry","controls","grid")):
        data=[row for batch in batches for row in batch[i]]
        if data:
            h.write(name+".csv",data)
        sizes[name]=len(data)
    (h.OUT/"run.json").write_text(json.dumps(dict(split="test",count=30,first=2551000,workers=3,
        matched_stress_per_worker=1,sizes=sizes,mujoco=batches[0][-2],dt=batches[0][-1],
        methods="ABCD",scenario=list(world.CASES),budget=64,live_transport=False),indent=2))
