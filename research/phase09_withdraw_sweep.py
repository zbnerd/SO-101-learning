"""Forward predict the open hand only. A separate static box represents the perceived cube."""
from copy import copy
from time import perf_counter
import numpy as np


def sat(c,R,h,xyz,U,r):
    """Signed projection gap over all face and edge axes. Positive implies separation."""
    eye=R.transpose(0,2,1)
    basis=np.broadcast_to(U.T,eye.shape)
    cross=np.cross(eye[:,:,None],basis[:,None]).reshape(len(R),9,3)
    axes=np.concatenate((eye,basis,cross),axis=1)
    lengths=np.linalg.norm(axes,axis=2)
    axes/=np.maximum(lengths,1.e-9)[...,None]
    g=abs(np.sum((xyz-c)[:,None]*axes,axis=2))-abs(axes@R)@h-abs(axes@U)@r
    g[lengths<1.e-9]=-np.inf
    return g.max(axis=1)


def sweep(pl,b,state,u,scene,profile=None):
    """20 samples per interval including servo dynamics. No changes to the world or its cube."""
    tic=perf_counter()
    p=pl.p
    m,mj=p.m,p.mj
    d=copy(p.d)
    ua=p.empty[-1][1]
    va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[p.qa]=state.q
    d.qvel[va]=state.velocity
    d.qacc_warmstart[va]=state.warm
    d.ctrl[ua]=state.ctrl
    mj.mj_forward(m,d)
    g=m.geom("block_shape").id
    width=scene["width"]
    xyz=np.r_[scene["xy"],b.floor+width/2]
    U=np.eye(3)
    U[:2,:2]=scene["R"]
    ids=p.pads+[int(x) for x in pl.robot[pl.mount] if x not in p.pads]
    vertices=[]
    body=[]
    gaps=[]
    warn=False
    peak=0.
    for cmd in u:
        prev=d.ctrl[ua].copy()
        for j in range(20):
            d.ctrl[ua]=prev+(cmd-prev)*(j+1)/20
            mj.mj_step(m,d)
            warn|=bool(d.ncon or d.warning.number.any())
            peak=max(peak,float(max(abs(d.qpos[p.qa]-d.ctrl[ua]))))
            # Temporarily query a box in the empty distance model only. No contact dynamics
            # with this stand-in. Original geometry restored before every subsequent step.
            x0,R0=d.geom_xpos[g].copy(),d.geom_xmat[g].copy()
            d.geom_xpos[g]=xyz
            d.geom_xmat[g]=U.ravel()
            ds=[mj.mj_geomDistance(m,d,k,g,.15,None) for k in ids]
            d.geom_xpos[g],d.geom_xmat[g]=x0,R0
            gaps.append([*ds[:2],min(ds[2:],default=.15)])
            body.append(np.column_stack((d.geom_xpos[ids[2:]],d.geom_xmat[ids[2:]])))
            vertices.append(np.column_stack((d.geom_xpos[p.pads],d.geom_xmat[p.pads])))
    sampled=perf_counter()
    gaps=np.asarray(gaps)*1000
    v=np.array(vertices)
    r=np.full(3,width/2)
    aabb=[]
    obb=[]
    for i,k in enumerate(p.pads):
        pos=v[:,i,:3]
        matrix=v[:,i,3:].reshape(-1,3,3)
        aabb.append((abs(pos-xyz)-abs(matrix)@m.geom_size[k]-abs(U)@r).max(1))
        obb.append(sat(pos,matrix,m.geom_size[k],xyz,U,r)*1000)
    minimum=gaps.min(0)
    motion=np.linalg.norm(np.diff(v[:,:,:3],axis=0),axis=2)
    radius=max(np.linalg.norm(m.geom_size[k]) for k in p.pads)
    bound=motion+radius*np.linalg.norm(np.diff(v[:,:,3:],axis=0),axis=2)
    boxed=perf_counter()
    # Independent hand geometry and table checks with the same predicted encoder trajectory.
    from phase09_place_motion import points_for
    from phase09_place_scan import edge
    from scipy.spatial import ConvexHull
    geometry=np.concatenate((v,np.asarray(body)),axis=1)
    shell=np.full(len(v),np.inf)
    floor=wall=np.inf
    for i,k in enumerate(ids):
        vertices=points_for(p,k)
        if len(vertices)>16:
            vertices=vertices[ConvexHull(vertices).vertices]
        for a in range(0,len(v),100):
            part=geometry[a:a+100,i]
            points=vertices@part[:,3:].reshape(-1,3,3).transpose(0,2,1)+part[:,None,:3]
            z=points[:,:,2]
            floor=min(floor,z.min()-b.floor)
            low=points[z<b.height+.008+b.uncertainty]
            if len(low):
                wall=min(wall,edge(low,b).min())
            if i>=2:
                local=(points-xyz)@U
                distance=np.maximum(local.min(1),-local.max(1)).max(1)-width/2
                dest=shell[a:a+len(part)]
                np.minimum(dest,distance*1000,out=dest)
    if profile is not None:
        profile.update(servo_convex_ms=1000*(sampled-tic),bounds_ms=1000*(boxed-sampled),
                       shell_ms=1000*(perf_counter()-boxed))
    result=dict(aabb_mm=1000*np.min(aabb),obb_mm=np.min(obb),convex_mm=gaps.min(),
                convex_endpoints=gaps[::20].min(),pred_left=obb[0].min(),pred_right=obb[1].min(),
                pred_body=shell.min(),start_gap=obb[0][0],loss=obb[0][0]-obb[0].min(),
                late_gap=obb[0][420:].min(),step_bound=1000*bound.max(),
                wall_mm=1000*(wall-.008-b.uncertainty),floor_mm=1000*floor,
                subdivisions=refine(obb[0],1000*bound[:,0],.75),
                servo_error=peak,proxy_alarm=int(warn),sweep_ms=1000*(perf_counter()-tic))

    if profile is not None and profile.get("benchmark"):
        # Off the command path. Compare the same 2160 positions, with no removed veto.
        from phase09_fsm_cost import compare
        profile.update(compare(v,m.geom_size[p.pads[0]],xyz,U,r,obb[0],1000*bound[:,0]))
    return result


def refine(gaps,motion,margin):
    """Count extra probes when a 30 Hz interval cannot be excluded by swept travel."""
    total=0
    stack=[(i,min(i+20,len(gaps)-1)) for i in range(0,len(gaps)-1,20)]
    while stack:
        a,b=stack.pop()
        if b-a<=1 or min(gaps[a],gaps[b])-motion[a:b].sum()>margin:
            continue
        total+=1
        k=(a+b)//2
        stack.extend([(a,k),(k,b)])
    return total


def safe(d):
    # The initial contact-side face has no certified absolute gap. Only allow separation.
    # 10 microns is a numerical non-advance tolerance, not a contact force threshold.
    e=.75+d["step_bound"]
    return (not d["proxy_alarm"] and d["loss"]<=.010 and d["late_gap"]>e
            and d["pred_right"]>e and d["pred_body"]>e and d["floor_mm"]>=1+d["step_bound"]
            and d["wall_mm"]>d["step_bound"])
