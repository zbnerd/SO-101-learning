"""Destination measurement from calibrated overhead depth. No object poses or labels."""
from dataclasses import dataclass

import cv2
import numpy as np

from phase09_lift import cam, arm, h, old, fb
from phase09_carry_stability import close, ramp_lift, plan


@dataclass
class Bin:
    name: str
    center: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    yaw: float
    height: float
    floor: float
    confidence: float
    uncertainty: float
    status: str
    coverage: float
    count: int


def cloud(packet):
    data, ref = packet
    depth, camera = data["top"]
    y,x = np.indices(depth.shape)
    rays = camera.rays(np.c_[x.ravel(),y.ravel()]).reshape(*depth.shape,3)
    return (camera.origin+rays*depth[...,None], camera.origin+rays*ref["top"][...,None],
            ref["top"]-depth>.002)


def destination(packet, width=.032):
    """Fit the rim, measure floor coverage in a swept disk. Any unseen centre is unsafe."""
    xyz, blank, mask = cloud(packet)
    z = xyz[:,:,2]
    candidates = []
    for region in cam.policy.ins.components(mask):
        pts = xyz[region]
        if len(pts)<650:
            continue
        rim = pts[(pts[:,2]>.043)&(pts[:,2]<.055)]
        if len(rim)<60:
            continue
        box = cv2.minAreaRect(rim[:,:2].astype(np.float32))
        xy = np.array(box[0])
        outer = np.array(box[1])
        yaw = np.deg2rad(box[2])
        if outer[1]>outer[0]:
            outer = outer[::-1]
            yaw += np.pi/2
        yaw = (yaw+np.pi/2)%np.pi-np.pi/2
        r = np.linalg.norm(rim[:,:2]-xy,axis=1)
        circular = np.std(r)<.005
        if circular:
            # Least-squares radial fit of the rim midsurface.
            x,y = rim[:,:2].T
            a,b,c = np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]
            xy = np.array([a,b])
            outer = np.full(2,2*(np.sqrt(c+a*a+b*b)+.002))
            yaw = 0.
        name = "round_bin" if circular else "square_bin"
        if not (.17<outer.min() and .19<outer.max()<.223):
            continue
        # Resolution-limited wall model. 4 mm wall is a calibrated shape prior.
        inner = outer-.008
        theta = np.arctan2(*(rim[:,:2]-xy).T[::-1])
        sectors = np.histogram(theta,bins=32,range=(-np.pi,np.pi))[0]
        coverage = np.mean(sectors>0)
        radius = width/np.sqrt(2)+.010
        near = np.linalg.norm(xyz[:,:,:2]-xy,axis=2)<radius
        floor_points = z[near & mask & (z>.002) & (z<.008)]
        floor = np.median(floor_points) if len(floor_points) else np.nan
        height = np.percentile(rim[:,2],95)
        # Negative evidence: a visible nominal floor is required across the footprint.
        seen = len(floor_points)*.004**2/(np.pi*radius**2)
        fraction = np.mean(mask[near] & (z[near]>.002) & (z[near]<.008)) if near.any() else 0.
        raised = near & mask & (z>.009)
        occluder = np.any(mask & (z>.058) & (np.linalg.norm(xyz[:,:,:2]-xy,axis=2)<outer.max()*.7))
        if coverage<.96 or occluder:
            status="occluded"
        elif raised.sum()>=2:
            status="occupied"
        elif fraction<.96 or seen<.8 or inner.min()/2<radius:
            status="unobserved"
        else:
            status="clear"
        candidates.append(Bin(name,xy,outer,inner,yaw,height,floor,
                              min(coverage,fraction,seen),.004+.01*(1-coverage),
                              status, coverage,len(floor_points)))
    if len(candidates)>1:
        return None,"ambiguous"
    if not candidates:
        if np.any(mask & (z>.058)):
            return None,"blocked_view"
        if np.any(mask & (z>.04)):
            return None,"uncertain"
        # Cannot infer global absence or a hidden destination behind the arm.
        return None,"not_seen"
    return candidates[0],candidates[0].status


def layout(seed, shape, shift=0.):
    rng = np.random.default_rng(seed)
    cube = np.array([.177,.15])+rng.uniform(-.005,.005,2)
    center = np.array([.112+shift,-.229])+rng.uniform(-.008,.008,2)
    angle = rng.uniform(-.12,.12)
    return [cam.scene.prop("block",cube,0),cam.scene.prop(shape,center,1,angle)]


def observe(t,r,seed,frame,condition="empty"):
    packet = t.snapshot(r,seed,frame)
    if condition in ("partial","full"):
        z,c = packet[0]["top"]
        y,x = np.indices(z.shape)
        rays = c.rays(np.c_[x.ravel(),y.ravel()]).reshape(*z.shape,3)
        dep = (.14-c.origin[2])/rays[:,:,2]
        p = c.origin+rays*dep[:,:,None]
        cover = (p[:,:,1]<(-.22 if condition=="partial" else -.01))
        z[cover] = np.minimum(z[cover],dep[cover])
    return packet, destination(packet)


def fields(b,reason):
    result = dict(reason=reason,detected=int(b is not None))
    if b is not None:
        result.update(name=b.name,x=b.center[0],y=b.center[1],z=b.height/2,
                      ox=b.outer[0],oy=b.outer[1],ix=b.inner[0],iy=b.inner[1],
                      floor=b.floor,yaw=b.yaw,height=b.height,uncertainty=b.uncertainty,
                      confidence=b.confidence,coverage=b.coverage,floor_pixels=b.count)
    return result


def score(layout,b,reason):
    bins = [it for it in layout if it["name"] in cam.scene.cat.DESTS]
    row = dict(**fields(b,reason),actual=len(bins),correct=0)
    if len(bins)==1:
        spec=bins[0]
        row.update(truth=spec["name"],tx=spec["xy"][0],ty=spec["xy"][1])
        if b is not None:
            err = np.linalg.norm(np.r_[b.center-spec["xy"],b.height/2-.024])
            row.update(xyz_mm=err*1000,correct=int(b.name==spec["name"] and err<=.01))
    return row


def initial(t,r,model,p,seed,first,review=None):
    if first is None or first.status!="clear":
        return None,"destination"
    obs,items,status = cam.servo.initial(t,r,model,seed,"block")
    if review is not None and obs is None and status=="scene":
        obs,items,status=review(t,r,model,seed,first,items)
    if obs is None:
        return None,status
    if len(items)!=2 or not any(o.class_name==first.name for o in items):
        return None,"class_disagreement"
    data,refs=t.snapshot(r,seed,0)
    obs.front_rgb,_=cam.front_color(t,r,data,refs,obs.item.top)
    src=cam.patch(data,refs,obs)
    u,c,why=cam.route(p,fb.Robot.read(t),items,cam.geo.proposals(obs))
    if u is None:
        return None,why
    recent=[]
    for cmd in u:
        result=cam.advance(t,cmd)
        if result!="ok":
            return None,result
        tcp,yaw=cam.geo.pad_pose(t.d,t.pads)
        recent.append(np.linalg.norm(tcp-c.pre)<.005 and abs(cam.geo.wrap(yaw-c.yaw))<np.deg2rad(10))
    if len(recent)<15 or not all(recent[-15:]):
        return None,"unsettled"
    return (obs,src,c,len(u)),"ready"


def session(t,r,p,model,seed,shape,mode,review=None):
    setup=layout(seed,shape)
    t.configure(seed,False)
    t.place(setup)
    packet,(first,status)=observe(t,r,seed,0)
    row=dict(seed=seed,shape=shape,**score(setup,first,status))
    pre,why=initial(t,r,model,p,seed,first,review)
    before,target=close(t,r,p,seed,pre,why)
    row.update(before,permit=0,lift=0,hold=0,post=0)
    if target is None:
        return row,None
    state=fb.Robot.read(t)
    u,reason=plan(p,state,target,mode)
    if reason!="clear":
        row["status"]="plan_"+reason
        return row,None
    score9j,_=ramp_lift(t,u,mode)
    row.update(score9j,permit=1)
    if score9j["abort"]:
        return row,None
    fresh,(b,reason)=observe(t,r,seed,401)
    row.update(post=1,**{"post_"+k:v for k,v in score(setup,b,reason).items()})
    if not consistent(first,b):
        return row,None
    row["delta_mm"]=1000*np.linalg.norm(first.center-b.center)
    return row,(first,b,fresh,target,state)


def consistent(original,b):
    return (original is not None and b is not None and b.status=="clear"
            and original.name==b.name and np.linalg.norm(original.center-b.center)<.055
            and abs(original.height-b.height)<.004)


def challenge(t,r,seed,kind,case,grids=None):
    """Independent observation fixtures, never the loaded arm. Opaque screens are depth corruptions."""
    specs = layout(seed,kind)
    t.configure(seed,False)
    t.place(specs)
    _,(prior,_) = observe(t,r,seed,0)
    t.configure(seed,False)
    if case=="absent":
        specs=specs[:1]
    elif case=="multiple":
        specs.append(cam.scene.prop("square_bin" if kind=="round_bin" else "round_bin",
                                    [.366,-.224],3))
    elif case=="changed":
        specs=layout(seed,kind,.032)
    elif case=="occupied":
        specs.append(cam.scene.prop("second_block",specs[1]["xy"],2))
    elif case=="arm":
        # An independent, parked pose aimed toward the negative Y half-table.
        t.d.qpos[t.qa[0]] = .8
    t.place(specs)
    if case=="occupied":
        t.d.joint("second_block_free").qpos[2] += .004
        t.mj.mj_forward(t.m,t.d)
    packet,(b,why)=observe(t,r,seed,1,case)
    xyz,ref,mask=cloud(packet)
    if grids is not None and b is not None and case in ("empty","occupied"):
        # Compressed height statistics, no raw camera image.
        x,y=np.rint((xyz[:,:,:2]-b.center)/.005).astype(int).transpose(2,0,1)
        k=mask & (abs(x)<=23) & (abs(y)<=23)
        heights=np.full((47,47),-1.)
        np.maximum.at(heights,(y[k]+23,x[k]+23),xyz[k,2]*1000)
        for j,a in enumerate(heights):
            grids.append(dict(seed=seed,kind=kind,case=case,y=j-23,**{str(i-23):round(v,2) for i,v in enumerate(a)}))
    centre=specs[1]["xy"] if len(specs)>1 else np.zeros(2)
    hidden=np.sum((np.linalg.norm(ref[:,:,:2]-centre,axis=2)<.104)&(ref[:,:,2]>.06))
    return dict(seed=seed,case=case,kind=kind,arm_pixels=hidden,
                approved=int(consistent(prior,b)),**score(specs,b,why))


def diagnostic(start,n,mode):
    from phase09_carry_stability import rig
    rows,controls,costs=[],[],[]
    import phase09_carry_world as world
    with rig() as (t,r,p,model):
        template=world.model_with_walls(t.mj)
        tested=set()
        for j in range(n):
            for i,name in enumerate(("round_bin","square_bin")):
                seed=start+j*2+i
                for case in ("empty","occupied","absent","partial","full","multiple","arm","changed"):
                    controls.append(challenge(t,r,seed,name,case))
                row,result=session(t,r,p,model,seed,name,mode)
                rows.append(row)
                h.write("bin_validation.csv",rows)
                h.write("bin_controls.csv",controls)
                print(seed,name,row["reason"],row["status"],row.get("post_reason"),flush=True)
                if result:
                    _,b,_,target,_=result
                    if name not in tested:
                        tested.add(name)
                        for key in world.CASES:
                            other=world.branch(t,template,key,name,seed)
                            with other.mj.Renderer(other.m,height=192,width=256) as rr:
                                packet,(v,reason)=observe(other,rr,seed,410)
                            print(name,key,reason,[(np.round(x,3).tolist(),np.round(d,3).tolist(),round(float(z),3))
                                                  for x,d,z in obstacles(packet)],flush=True)
                    state=fb.Robot.read(t)
                    _,yaw=arm.pose(p,state.q)
                    for z in (.068,.088,.108,.128):
                        u=arm.solve(p,state.q,np.r_[b.center,z],yaw,state.q[5],0)
                        costs.append(dict(seed=seed,goal=z,ik=int(u is not None),
                                          **({} if u is None else {f'q{k}':v for k,v in enumerate(u)})))
    h.write("bin_validation.csv",rows)
    h.write("bin_controls.csv",controls)
    if costs:
        h.write("bin_goals.csv",costs)


def obstacles(packet):
    """Measured obstacle envelopes. Search all foreground above 58 mm and low isolated objects."""
    xyz,_,mask=cloud(packet)
    z=xyz[:,:,2]
    result=[]
    for band in (mask&(z>.058),mask&(z>.009)&(z<=.058)):
        for region in cam.policy.ins.components(band):
            pts=xyz[region]
            if len(pts)<8:
                continue
            height=np.percentile(pts[:,2],98)
            top=pts[pts[:,2]>=height-.002]
            if len(top)<5:
                continue
            low,high=top[:,:2].min(0),top[:,:2].max(0)
            if np.max(high-low)<.017:
                continue
            result.append(((low+high)/2,(high-low)/2+.004,height))
    return result
