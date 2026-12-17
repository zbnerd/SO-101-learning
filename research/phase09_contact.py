"""Kaggle CPU. Paired 9i static cube evaluation. End the simulation at contact classification."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import phase09_recovery as cam
import phase09_pinch as arm
from phase09_pinch import h, geo, fb, Target

METHODS=("oracle","fixed","visual","gentle","centered","opening","adaptive")
START={"validation":2301000,"test":2311000}


def truth(t):
    obj=t.d.body("block")
    return obj.xpos.copy(),np.arctan2(obj.xmat[3],obj.xmat[0])


def sensed(t, closing):
    """Two scalar pad transducers plus robot contact alarm. IDs only go to the audit label."""
    mj,m,d=t.mj,t.m,t.d
    f=np.zeros(2)
    wrench=np.empty(6)
    bodies=[set(),set()]
    alarm=False
    for i,pair in enumerate(d.contact.geom):
        for side,g in enumerate(pair):
            if m.body_rootid[m.geom_bodyid[g]]!=m.body("base").id:
                continue
            if g not in t.pads or not closing:
                alarm=True
            if g in t.pads:
                k=t.pads.index(g)
                mj.mj_contactForce(m,d,i,wrench)
                f[k]+=max(wrench[0],0.)
                if wrench[0]>0:
                    bodies[k].add(int(m.geom_bodyid[pair[1-side]]))
    return f,alarm,bodies


def execute(t,u,stage,log):
    closing=stage=="close"
    for cmd in u:
        t.d.ctrl[t.ua]=cmd
        peak=np.zeros(2)
        stop=None
        for sub in range(h.obj.SUBSTEPS):
            t.mj.mj_step(t.m,t.d)
            f,alarm,bodies=sensed(t,closing)
            peak=np.maximum(peak,f)
            if t.d.warning.number.any() or alarm or max(f)>arm.FORCE_MAX:
                stop="collision" if alarm else "overload" if max(f)>arm.FORCE_MAX else "warning"
                break
        t.mj.mj_forward(t.m,t.d)
        tcp,axis=geo.pad_pose(t.d,t.pads)
        gap=h.gap_distance(t.m,t.d,t.pads)*1000
        # Everything below is for post-hoc audit. Body IDs and true pose never enter the command.
        pos,yaw=truth(t)
        same=bodies[0]&bodies[1]
        log.append(dict(stage=stage,frame=len(log),time=t.d.time,substeps=sub+1,
                    x=tcp[0],y=tcp[1],z=tcp[2],axis=axis,roll=t.d.qpos[t.qa[4]],jaw=t.d.qpos[t.qa[5]],
                    pan_cmd=cmd[0],lift_cmd=cmd[1],elbow_cmd=cmd[2],flex_cmd=cmd[3],roll_cmd=cmd[4],
                    jaw_cmd=cmd[5],gap_mm=gap,left=f[0],right=f[1],peak_n=max(peak),
                    cube_x=pos[0],cube_y=pos[1],cube_z=pos[2],cube_yaw=yaw,
                    same_cube=int(t.m.body("block").id in same),other_contact=int(any(
                        b!=t.m.body("block").id for tags in bodies for b in tags)),alarm=stop or ""))
        if stop:
            return stop
    return "ok"


def view_target(obs,yaw):
    # For this restricted class only, side length equals visible height above the table.
    surface=obs.xyz[obs.xyz[:,2] > obs.item.top[2]-.002]
    if len(surface)<10:
        return None
    _,angle,xy=geo.axes(surface[:,:2])
    top=float(np.median(surface[:,2]))
    a=yaw+geo.wrap(angle-yaw,np.pi/2)
    if not (.024<=top<=.032) or abs(a-yaw)>.15:
        return None
    return Target(xy,a,top,top)


def initial(t,r,model,p,seed):
    obs,items,src,status=cam.prepare(t,r,model,seed,"static")
    if obs is None or len(items)!=1:
        return None,status
    u,c,why=cam.route(p,fb.Robot.read(t),items,geo.proposals(obs))
    if u is None:
        return None,why
    recent=[]
    for cmd in u:
        result=cam.advance(t,cmd)
        if result!="ok":
            return None,result
        tcp,yaw=geo.pad_pose(t.d,t.pads)
        recent.append(np.linalg.norm(tcp-c.pre)<.005 and abs(geo.wrap(yaw-c.yaw))<np.deg2rad(10))
    if len(recent)<15 or not all(recent[-15:]):
        return None,"unsettled"
    return (obs,src,c,len(u)),"ready"


def empty_control(t, u, width_mm):
    """Paired sensor negative. Replay an already checked closure on a separate empty fixture."""
    import copy
    empty=copy.copy(t)
    empty.d=copy.copy(t.d)
    empty.d.joint("block_free").qpos[:3]=[-60,-32,-5]
    empty.mj.mj_forward(empty.m,empty.d)
    start_gap=1000*h.gap_distance(empty.m,empty.d,empty.pads)
    log=[]
    status=execute(empty,u,"close",log)
    result=arm.verdict([(x["gap_mm"],x["left"],x["right"]) for x in log],start_gap,width_mm)
    return dict(status=status,prediction=result,initial_mm=start_gap,final_mm=log[-1]["gap_mm"],
                peak_n=max(x["peak_n"] for x in log),frames=len(log))


def run(t,r,p,seed,pre,method,log,row,controls):
    obs,src,c,n=pre
    if method=="oracle":
        xy,yaw=truth(t)
        goal=Target(xy[:2],c.yaw+geo.wrap(yaw-c.yaw,np.pi/2),.028,.028)
    else:
        goal=view_target(obs,c.yaw)
    if goal is None:
        return "width"
    row.update(started=1,pre_frames=n,first_x=goal.xy[0],first_y=goal.xy[1],first_axis=goal.yaw)
    for stage,z,count in (("approach",.068,32),("lower",.018,40),("close",.018,0)):
        if stage=="lower" and method not in ("oracle","fixed"):
            fresh,status=cam.frontal(t,r,obs,src,t.snapshot(r,seed,n+len(log)),n+len(log))
            row["view"]=status
            if fresh is None:
                return "vision_"+status
            new=view_target(fresh,c.yaw)
            if new is None or np.linalg.norm(new.xy-goal.xy)>.005:
                return "inconsistent"
            goal=new
        adaptive=method in ("opening","adaptive")
        angle=arm.angle_for(p,min(.0394,goal.width+.009)) if adaptive else .48
        state=fb.Robot.read(t)
        row.update(width_mm=goal.width*1000,open_rad=angle,x_est=goal.xy[0],y_est=goal.xy[1],axis_est=goal.yaw)
        mode={"opening":"centered","gentle":"gentle","centered":"centered","adaptive":"adaptive"}.get(method,"fixed")
        u=(arm.closure(p,state.ctrl,goal,mode) if stage=="close" else
           arm.path(p,state.ctrl,goal,z,angle,count))
        if u is not None:
            cost=arm.rates(state.ctrl,u)
            for key,x in zip(("speed","accel","jerk"),cost):
                row[key]=max(row.get(key,0),x)
        check=arm.preview(p,state,u,goal,stage=="close")
        if check!="clear":
            return stage+"_"+check
        if stage=="close":
            tick=perf_counter()
            controls.append(dict(seed=seed,method=method,**empty_control(t,u,row["width_mm"])))
            row["control_s"]=perf_counter()-tick
        result=execute(t,u,stage,log)
        if result!="ok":
            return stage+"_"+result
        if stage=="lower":
            row["down"]=1
            pos,axis=geo.pad_pose(t.d,t.pads)
            if np.linalg.norm(pos-np.r_[goal.xy,z])>.005 or abs(geo.wrap(axis-goal.yaw))>np.deg2rad(10):
                return "residual"
    return "finished"


def score(row,log,start):
    origin,angle=start
    row.update(frames=len(log),wrong=0,collision=0,early=0,overload=0,hit=0,qualified=0,empty=0,
               descended=0,prediction="no_close",classified=0)
    if not log:
        return
    row["wrong"]=int(1000*np.linalg.norm(origin[:2]-[row["x_est"],row["y_est"]])>10)
    xyz=np.array([[x["cube_x"],x["cube_y"],x["cube_z"]] for x in log])
    tcp=np.array([[x["x"],x["y"],x["z"]] for x in log])
    rel=xyz-tcp
    rot=np.abs(np.rad2deg(np.unwrap([angle]+[x["cube_yaw"] for x in log])-angle))
    row.update(collision=int(any(x["alarm"]=="collision" or x["other_contact"] for x in log)),
               early=int(any(x["alarm"]=="collision" and x["stage"]!="close" for x in log)),
               overload=int(any(x["alarm"]=="overload" for x in log)),
               push_mm=1000*np.linalg.norm(xyz-origin,axis=1).max(),turn_deg=rot.max(),
               peak_n=max(x["peak_n"] for x in log),sim_s=log[-1]["time"])
    down=[x for x in log if x["stage"]=="lower"]
    if not row["down"]:
        return
    end=down[-1]
    err=np.linalg.norm([end["x"]-origin[0],end["y"]-origin[1],end["z"]-.018])*1000
    deg=abs(np.rad2deg(geo.wrap(end["axis"]-angle,np.pi/2)))
    row.update(error_mm=err,deg=deg,descended=int(err<=5 and deg<=10 and not row["early"]))
    closed=[x for x in log if x["stage"]=="close"]
    if not closed:
        return
    pred=arm.verdict([(x["gap_mm"],x["left"],x["right"]) for x in closed],
                     end["gap_mm"],row["width_mm"])
    both=len(closed)>=3 and all(x["same_cube"] for x in closed[-3:])
    row.update(prediction=pred,classified=1,hit=int(both),empty=int(not any(
        x["peak_n"]>0 for x in closed)),gap_mm=log[-1]["gap_mm"],before_mm=end["gap_mm"],
        relative_mm=1000*np.linalg.norm(rel[-1]-rel[-len(closed)-1]),
        qualified=int(row["status"]=="finished" and both and pred=="bilateral_candidate"
                      and row["descended"] and not row["wrong"] and not row["collision"] and row["push_mm"]<=2 and row["turn_deg"]<=5))


def main(split,count):
    import copy
    t,model=cam.ParkedRig(),cam.policy.load()
    t.background=cam.Table()
    t.background.configure(1,False)
    t.background.place([])
    p=cam.paths.Planner(cam.trial.scenes.setup())
    p.m.opt.enableflags=t.m.opt.enableflags
    rows,trace,controls=[],[],[]
    with t.mj.Renderer(t.m,height=192,width=256) as r, t.mj.Renderer(
            t.background.m,height=192,width=256) as empty:
        t.blank_renderer=empty
        for seed in range(START[split],START[split]+count):
            tick=perf_counter()
            pre,status=initial(t,r,model,p,seed)
            pre_s=perf_counter()-tick
            saved=copy.copy(t.d)
            for method in METHODS:
                t.d=copy.copy(saved)
                start=truth(t)
                log=[]
                row=dict(seed=seed,method=method,started=0,down=0,pre_s=pre_s)
                tick=perf_counter()
                row["status"]=status if pre is None else run(t,r,p,seed,pre,method,log,row,controls)
                row.update(wall_s=perf_counter()-tick-row.get("control_s",0))
                score(row,log,start)
                rows.append(row)
                trace.extend(dict(seed=seed,method=method,**x) for x in log)
                print(seed,method,row["status"],row["hit"],row.get("push_mm"),flush=True)
    h.write("contact.csv",rows)
    h.write("empty.csv",controls)
    h.write("pinch_trace.csv",trace)
    (h.OUT/"contact.json").write_text(json.dumps(dict(split=split,seeds=[START[split],count],
        methods=METHODS,empty_gap_deficit_mm=1,descent_z=.018,observe_z=.068,rate=30,substeps=h.obj.SUBSTEPS,limits=arm.MAX_RATE.tolist(),
        force_max=arm.FORCE_MAX,touch=arm.TOUCH,mj=t.mj.__version__,np=np.__version__,
        scripts={n:h.digest(Path(n)) for n in ("phase09_jaw.py","phase09_pinch.py","phase09_contact.py")}),indent=2))


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
