"""Position-controlled exits. Kinematic inputs only, in base metres and radians."""
from copy import copy
from time import perf_counter
import numpy as np

from phase09_place_task import arm,fb,motion,scan
from phase09_withdraw_audit import Trace


def estimate(t,r,pl,b,seed,profile=None):
    """Combine calibrated oblique views with a post-release fixed-face prior."""
    tic=perf_counter()
    clouds=scan.depths(t,r,seed,8)
    if profile is not None:
        profile["camera_ms"]=1000*(perf_counter()-tic)
    points=np.vstack(clouds)
    width=2*pl.half[0]
    state=fb.Robot.read(t)
    tcp,yaw=arm.pose(pl.p,state.q)
    axis=np.array([np.cos(yaw),np.sin(yaw)])
    axes=scan.rotation(yaw)
    # Surface normals of the fixed pad are a better reference than the oblique moving pad.
    R=t.d.geom_xmat[t.pads[0]].reshape(3,3)
    n=R[:2,0].copy()
    n*=np.sign(n@axis)/np.linalg.norm(n)
    axes=scan.rotation(np.arctan2(n[1],n[0]))
    fixed=t.d.geom_xpos[t.pads[0],:2]
    # Use the fixed inner face as a one-sided bound, never move into it after release.
    x0=fixed+n*(t.m.geom_size[t.pads[0],0]+width/2)
    initial=x0+n*0.00025
    local=(points[:,:2]-initial)@axes
    near=(abs(local)<width/2+.003).all(1)
    top=local[near & (abs(points[:,2]-b.floor-width)<.0013)]
    # The pad obscures edge returns. Estimate centre from the observed silhouette.
    bounds=np.percentile(top,[1,99],axis=0) if len(top) else np.zeros((2,2))
    offset=bounds.mean(0)
    valid=len(top)>=12 and np.all(np.diff(bounds,axis=0)>.015) and np.linalg.norm(offset)<.005
    delta=np.clip(offset,[-.00025,-.002],[.001,.002])
    xy=initial+axes@delta
    width_shift=(tcp[:2]-xy)@n
    return dict(xy=xy,R=axes,n=n,width=width,candidate=np.clip(width_shift,.002,.004),
                valid=bool(valid),pixels=len(top),offset=offset,prior=initial)


def path(p,state,method,scene,original,profile=None):
    """P reproduces A from encoders, B locks pitch, C postpones tilt, D and E first separate."""
    if method=="A":
        return original,"planned"
    if method=="E" and not scene["valid"]:
        return None,"uncertain"
    if np.max(abs(state.velocity))>.02:
        return None,"moving"
    q=state.q.copy()
    start,yaw=arm.pose(p,q)
    tilt=np.pi/2-sum(q[1:4])
    # Preserve loaded control offsets. Do not command a jump to measured encoder angles.
    offset=state.ctrl-q
    control=[]
    pos=start.copy()
    phi=tilt
    steps=[]
    if method in ("D","E"):
        span=.003 if method=="D" else scene["candidate"]
        steps.append((np.r_[start[:2]-span*scene["n"],start[2]],tilt,21))
    if method=="C":
        steps.append((start+[0,0,.034],tilt,40))
    goal=steps[-1][0].copy() if steps else start.copy()
    goal[2]=start[2]+.080
    steps.append((goal,tilt if method=="B" else .30,75 if method!="C" else 62))
    for dest,pitch,count in steps:
        for s in arm.ramp(count):
            z=pos+s*(dest-pos)
            tic=perf_counter()
            q=arm.solve(p,q,z,yaw,state.q[5],phi+s*(pitch-phi))
            if profile is not None:
                profile["ik_ms"]=profile.get("ik_ms",0)+1000*(perf_counter()-tic)
            if q is None:
                return None,"ik_at_"+str(round((z[2]-start[2])*1000))
            control.append(q+offset)
        pos,phi=dest,pitch
    return np.vstack([control,np.tile(control[-1],(12,1))]),"encoder"


def branch(t,path):
    """Independent physics audit of one proposed exit. Never used to authorize a command."""
    import phase09_place_task as base
    clone=copy(t)
    clone.d=copy(t.d)
    clone.mj=t.mj.api
    log=clone.mj=Trace(clone)
    log.stage="withdraw"
    sensors=base.Sensors(clone)
    stop="clear"
    for cmd in path:
        prev=clone.d.ctrl[t.ua].copy()
        for j in range(20):
            clone.d.ctrl[t.ua]=prev+(cmd-prev)*((j+1)/20)
            log.mj_step(clone.m,clone.d)
            f,alarm,load=sensors.read(clone)
            if alarm or clone.d.warning.number.any() or load>3:
                stop="alarm"
            elif max(f)>=arm.TOUCH:
                stop="sticky"
            if stop!="clear":
                break
        log.mj_forward(clone.m,clone.d)
        if stop!="clear":
            break
    return dict(stop=stop,**log.totals()),log.samples


class Compare:
    def __init__(self):
        self.rows=[]
        self.samples=[]

    def exit(self,t,r,pl,b,original,record):
        seed=record["seed"]
        state=fb.Robot.read(t)
        scene=estimate(t,r,pl,b,seed)
        for method in "APBCDE":
            row=dict(seed=seed,method=method,kind=b.name,heldout=int(seed>=2701000),
                     visible=int(scene["valid"]),pixels=scene["pixels"],shift_mm=scene["candidate"]*1000,
                     error_mm=1000*np.linalg.norm(scene["xy"]-t.d.body("block").xpos[:2]),
                     q_gap=max(abs(state.q-state.ctrl)),v=max(abs(state.velocity)))
            self.rows.append(row)
            tic=perf_counter()
            u,tag=path(pl.p,state,method,scene,original)
            why,gap=motion.check(pl,b,state,u,"withdraw") if u is not None else (tag,None)
            row.update(check=why,floor_gap=gap,ms=1000*(perf_counter()-tic))
            if why!="clear":
                continue
            from phase09_withdraw_sweep import sweep
            row.update(sweep(pl,b,state,u,scene))
            score,samples=branch(t,u)
            row.update(score)
            if seed<2701000 or seed in (2701000,2701001):
                self.samples.extend(dict(seed=seed,method=method,**s) for s in samples)
            print(seed,method,score["stop"],score["min_left"],flush=True)
        return None,"audit_only"
