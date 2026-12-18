"""Bounded counterfactuals. No robot commands follow an IK or camera diagnosis."""
import numpy as np
from phase09_place import transfer_plan, bins, rig, arm, fb, h, old
from phase09_carry_stability import plan, close
import phase09_lift as lift


def variants(pl,point):
    q=pl.state.q.copy()
    for tilt in (pl.tilt,.26,.36,.46):
        yield "original",q,point,tilt,pl.yaw
    for start in ((pl.p.lo+pl.p.hi)/2,q*np.array([0,1,1,1,-1,1])):
        for tilt in (pl.tilt,.26,.36,.46):
            yield "multistart",start,point,tilt,pl.yaw
    for tilt in np.arange(.05,.61,.05):
        yield "pitch",q,point,tilt,pl.yaw
    for dy in [-np.pi/2,np.pi/2,-.06,.06]:
        yield "yaw",q,point,pl.tilt,pl.yaw+dy
    for dx in ([-.006,0.,0.],[.006,0.,0.],[0.,.006,0.],[0.,-.006,0.]):
        yield "offset",q,point+dx,pl.tilt,pl.yaw
    yield "higher",q,point+[0,0,.005],pl.tilt,pl.yaw


def diagnose(pl,point,seed):
    p=pl.p
    rows=[]
    for method,start,xyz,tilt,yaw in variants(pl,point):
        def residual(x):
            a,b=arm.pose(p,np.r_[x,pl.state.q[5]])
            return np.r_[a-xyz,.07*arm.geo.wrap(b-yaw),.1*(sum(x[1:4])-np.pi/2+tilt)]
        sol=arm.solve(p,start,xyz,yaw,pl.state.q[5],tilt)
        lo,hi=p.lo[:5]+.001,p.hi[:5]-.001
        x=np.clip(start[:5],lo,hi)
        for i in range(60):
            e=residual(x)
            J=np.column_stack([(residual(x+d)-e)*1e5 for d in np.eye(5)*1e-5])
            if np.linalg.norm(e)<1e-6 or i==59:
                break
            step=J.T@np.linalg.solve(J@J.T+.004**2*np.eye(5),e)
            x=np.clip(x-np.clip(step,-.25,.25),lo,hi)
        margin=np.minimum(x-lo,hi-x)
        rows.append(dict(seed=seed,method=method,tilt=tilt,dyaw=yaw-pl.yaw,
            dx_mm=(xyz[0]-point[0])*1000,dy_mm=(xyz[1]-point[1])*1000,
            z_mm=xyz[2]*1000,ik=int(sol is not None),
            dls=int(np.linalg.norm(e[:3])<=.0005 and max(abs(e[3:]))<=.0005),
            err_mm=np.linalg.norm(e[:3])*1000,angle=e[3]/.07,pitch=e[4]/.1,
            sigma=np.linalg.svd(J,compute_uv=False).min(),bound=margin.argmin(),room=margin.min()))
    return rows

def observe(t,r,model,seed,shift):
    try:
        t.m.cam_pos[t.top]=t.pos+np.r_[shift,0.]
        t.mj.mj_forward(t.m,t.d)
        _,(dest,reason)=bins.observe(t,r,seed,0)
        obs,items,status=bins.cam.servo.initial(t,r,model,seed,"block")
        valid=(reason=="clear" and obs is not None and len(items)==2 and
               any(x.class_name==dest.name for x in items))
        return dict(status=status,reason=reason,count=len(items),permit=int(valid),
                    confidence=max([o.confidence for o in items if o.class_name=="block"],default=0))
    finally:
        t.m.cam_pos[t.top]=t.pos
        t.mj.mj_forward(t.m,t.d)


def camera(t,r,model,seed,case):
    shape=("round_bin","square_bin")[seed%2]
    cube,dest=bins.layout(seed,shape)
    prop=bins.cam.scene.prop
    layout={"positive":[cube,dest],"absent":[dest],
        "unknown":[prop("puck",cube["xy"]),dest],
        "multiple":[cube,prop("second_block",[.23,.09]),dest],
        "overlap":[cube,prop("puck",cube["xy"]+[.018,0]),dest]}[case]
    t.configure(seed,False)
    t.place(layout)
    return [dict(seed=seed,case=case,index=i,**observe(t,r,model,seed,shift))
            for i,shift in enumerate(([0.,0.],[.014,0],[0.,-.014],[-.014,0]))]


def slip(t,r,p,model,seed,mu):
    pre,status=old.initial(t,r,model,p,seed)
    before,target=close(t,r,p,seed,pre,status)
    row=dict(seed=seed,mu=mu or "nominal",status=before["status"],frames=0)
    if target is None:
        return row,[]
    u,why=plan(p,fb.Robot.read(t),target,"E")
    if why!="clear":
        return dict(row,plan=why),[]
    d=t.d
    origin=(d.body("block").xpos[2],t.tcp(),lift.audit.relative(d),d.qpos[t.qa[5]])
    log=[]
    count=0
    for cmd in u:
        prev=d.ctrl[t.ua].copy()
        for j in range(20):
            d.ctrl[t.ua]=prev+(cmd-prev)*(j+1)/20
            t.mj.mj_step(t.m,d)
            labels,alarm=lift.measure(t,origin)
            n=s=0.
            wrench=np.empty(6)
            for i,pair in enumerate(d.contact.geom):
                if any(g in pair for g in t.pads):
                    t.mj.mj_contactForce(t.m,d,i,wrench)
                    n+=max(0,wrench[0])
                    s+=np.linalg.norm(wrench[1:3])
            ratio=s/max(n,1.e-6)
            count=count+1 if n>.30 and ratio<.035 else 0
            ms=1000*(row["frames"]+1)*t.m.opt.timestep
            if count>=12:
                row.setdefault("shear_ms",ms)
            if labels["slip_mm"]>2:
                row.setdefault("slip_ms",ms)
            if alarm:
                row.update(alarm_ms=ms,reason=alarm)
            if row["frames"]%20==0 or alarm:
                log.append(dict(seed=seed,mu=row["mu"],time_ms=ms,n=n,tangent=s,
                                ratio=ratio,slip_mm=labels["slip_mm"]))
            row["frames"]+=1
            if alarm:
                return row,log
        t.mj.mj_forward(t.m,d)
    return row,log


def studies():
    poses=[]
    views=[]
    summary=[]
    trace=[]
    with rig() as (t,r,p,model):
        for seed in (2611003,2611021):
            row,res=bins.session(t,r,p,model,seed,"square_bin","E")
            pl,u,reason=transfer_plan(t,p,res,seed,"B",row)
            poses+=diagnose(pl,np.r_[pl.goal_xy,row["plan_goal_z"]],seed)
        h.write("poses.csv",poses)
        for seed in (2611008,2611017,2611019,2611022,*range(2712000,2712006)):
            cases=["positive"] if seed<2700000 else ["positive","absent","unknown","multiple","overlap"]
            for case in cases:
                views+=camera(t,r,model,seed,case)
        h.write("views.csv",views)
    for mu in (None,.025):
        with rig() as inputs:
            lift.fixture(inputs[0],mu=mu)
            for seed in range(2713000,2713006):
                row,log=slip(*inputs,seed,mu)
                summary.append(row)
                trace+=log
    h.write("slip.csv",summary)
    h.write("shear.csv",trace)
