"""Bounded planning from encoder state and measured objects. No live scene, IDs or truth."""
from time import perf_counter
import numpy as np

from phase09_lift import arm,cam,h

MARGIN=.008
HZ=30


def trajectory(state, chain):
    """Separate timing from geometric search. Keep jaw control constant, not measured angle."""
    segments=[]
    prev=state.q
    for q in chain:
        span=max(abs(q[:5]-prev[:5]))
        frames=max(18,int(np.ceil(HZ*max(1.875*span/1.2,np.sqrt(5.78*span/3),np.cbrt(60*span/45)))))
        u=prev+arm.ramp(frames)[:,None]*(q-prev)
        u[:,:5]+=state.ctrl[:5]-state.q[:5]
        u[:,5]=state.ctrl[5]
        segments.append(u)
        prev=q
    return np.vstack([*segments,np.tile(segments[-1][-1],(9,1))])


def extent(rotation,half):
    return np.abs(rotation)@half


def gap(centers,half,xyz,ext):
    delta=abs(centers[:,None,:]-xyz[None,:,:])-half[:,None,:]-ext[None,:,:]
    return np.linalg.norm(np.maximum(delta,0),axis=2)+np.minimum(np.max(delta,axis=2),0)


def connect(start,goal,edge,rng,lo,hi,budget=64):
    """Two alternating trees. Return a path excluding start and including goal."""
    trees=[[(start,-1)],[(goal,-1)]]
    def extend(tree,sample):
        k=np.argmin([np.linalg.norm(sample-q) for q,_ in tree])
        q=tree[k][0]
        step=sample-q
        distance=np.linalg.norm(step)
        y=q+step*min(1.,.30/max(distance,1e-12))
        if not edge(q,y):
            return False,False
        tree.append((y,k))
        return True,distance<=.30
    def reverse(tree):
        k=len(tree)-1
        out=[]
        while k>=0:
            q,k=tree[k]
            out.append(q)
        return out
    for i in range(budget):
        a,b=trees[::1 if i%2==0 else -1]
        sample=start+(goal-start)*rng.random()
        sample[:5]+=rng.normal(0,[.14,.27,.25,.20,.14])
        sample[1]-=.19
        sample=np.clip(sample,lo,hi)
        if not extend(a,sample)[0]:
            continue
        for _ in range(12):
            ok,done=extend(b,a[-1][0])
            if not ok:
                break
            if done:
                raw=reverse(trees[0])[::-1]+reverse(trees[1])[1:]
                out=[]
                j=0
                while j<len(raw)-1:
                    for k in range(len(raw)-1,j,-1):
                        if k==j+1 or edge(raw[j],raw[k]):
                            out.append(raw[k])
                            j=k
                            break
                return out
    return None


class Planner:
    def __init__(self,p,state,closed,target,bin_est,obstacles):
        self.p,self.state,self.bin=p,state,bin_est
        self.obstacles=obstacles
        self.check_s=0.
        self.checks=0
        self.robot=cam.paths.old.robot_ids(p.m)
        self.bounds=p.m.geom_aabb[self.robot]
        self.mount=np.isin(p.m.geom_bodyid[self.robot],
                            [p.m.body("gripper").id,p.m.body("moving_jaw_so101_v1").id])
        cam.paths.scenes.reset(p.mj,p.m,p.d,p.qa,p.empty[-1][1],h.sample(0,"empty"))
        arm.pose(p,closed.q)
        grip=p.d.body("gripper")
        self.local=grip.xmat.reshape(3,3).T@(np.r_[target.xy,target.width/2]-grip.xpos)
        sn,cs=np.sin(target.yaw),np.cos(target.yaw)
        self.rotation=grip.xmat.reshape(3,3).T@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
        self.half=np.full(3,target.width/2)
        # No subtraction of existing margin. Extra envelope for tilt, slip and tracking.
        self.pad_margin=MARGIN+bin_est.uncertainty+.002
        self.payload_margin=self.pad_margin+.002+np.linalg.norm(self.half)*np.sin(np.deg2rad(5))
        radius=np.linalg.norm(bin_est.outer)/2 if bin_est.name=="square_bin" else max(bin_est.outer)/2
        cells=[(bin_est.center,np.full(2,radius),bin_est.height),*obstacles]
        self.centers=np.array([np.r_[xy,z/2] for xy,_,z in cells])
        self.sizes=np.array([np.r_[half+.012,z/2] for _,half,z in cells])
        self.tcp,self.yaw=arm.pose(p,state.q)
        self.tilt=np.pi/2-sum(state.q[1:4])
        _,c,e,_=self.boxes(state.q)
        self.goal_xy=bin_est.center-(c[-1]-self.tcp)[:2]
        self.below=max(self.tcp[2]-c[-1,2]+e[-1,2]+self.payload_margin,
                       self.tcp[2]-np.min((c[:-1,2]-e[:-1,2])[self.mount])+self.pad_margin)
        self.z_safe=max(bin_est.height,self.sizes[:,2].max()*2)+self.below

    def boxes(self,q):
        p=self.p
        p.d.qpos[p.qa]=q
        p.mj.mj_fwdPosition(p.m,p.d)
        tcp=p.d.geom_xpos[p.pads].mean(0)
        rot=p.d.geom_xmat[self.robot].reshape(-1,3,3)
        c=p.d.geom_xpos[self.robot]+np.einsum("ijk,ik->ij",rot,self.bounds[:,:3])
        e=np.einsum("ijk,ik->ij",np.abs(rot),self.bounds[:,3:])
        g=p.d.body("gripper")
        R=g.xmat.reshape(3,3)
        cube=g.xpos+R@self.local
        return tcp,np.vstack((c,cube)),np.vstack((e,extent(R@self.rotation,self.half))),p.d.ncon

    def inspect(self,q):
        tic=perf_counter()
        tcp,c,e,collision=self.boxes(q)
        clearance=gap(c,e,self.centers,self.sizes)
        clearance[:-1]-=self.pad_margin
        clearance[-1]-=self.payload_margin
        low=min(clearance.min(),c[-1,2]-e[-1,2]-self.payload_margin)
        self.check_s+=perf_counter()-tic
        self.checks+=1
        return tcp,low,collision,c,e

    def edge(self,q0,q1):
        steps=max(1,int(np.ceil(np.max(abs(q1-q0))/.035)))
        for q in np.linspace(q0,q1,steps+1)[1:]:
            _,clearance,alarm,_,_=self.inspect(q)
            if alarm or clearance<=0:
                return False
        return True

    def ik(self,start,point):
        for tilt in (self.tilt,.26,.36,.46):
            sol=arm.solve(self.p,start,point,self.yaw,self.state.q[5],tilt)
            if sol is not None:
                return sol
        return None

    def waypoints(self,method,rise,seed):
        """A joint direct, B height via, C lateral choice, D bidirectional search."""
        s=self.state.q
        top=self.tcp[2]+(rise-50)*.001 if rise else max(self.tcp[2],max(self.bin.height,max((z for _,_,z in self.obstacles if z<=.079),default=0))+self.below+.014)
        end=np.r_[self.goal_xy,top]
        q=self.ik(s,end)
        if q is None:
            return None,"goal_ik",top
        if method=="A":
            return [q],"direct",top
        if method=="D":
            chain=connect(s,q,self.edge,np.random.default_rng(seed),self.p.lo,self.p.hi)
            return chain,"rrt_connect" if chain else "budget",top
        via=self.ik(s,np.r_[self.tcp[:2],top])
        if via is None:
            return None,"via_ik",top
        if method=="B":
            return [via,q],"raised",top
        # Evaluate both directions instead of setting a side from the scenario label.
        for dx in (.114,-.067,.145,-.090):
            mid=self.ik(via,[.18+dx,0.,top])
            if mid is not None and self.edge(s,via) and self.edge(via,mid) and self.edge(mid,q):
                return [via,mid,q],"outer" if dx>0 else "inner",top
        return None,"budget",top

    def generate(self,method,seed,rise=0):
        self.check_s=0.
        self.checks=0
        tick=perf_counter()
        path,why,level=self.waypoints(method,rise,seed)
        rec=dict(method=method,rise=rise,goal_z=level,status=why,planned=0,
                 ik_failed=int(why.endswith("_ik")),search_ms=1000*(perf_counter()-tick))
        if path is None:
            rec.update(check_ms=self.check_s*1000,plan_ms=1000*(perf_counter()-tick))
            return rec,None,[]
        u=trajectory(self.state,path)
        cost=arm.rates(self.state.ctrl,u)
        rec.update(zip(("v","a","jerk"),cost))
        if not np.all((self.p.lo<=u)&(u<=self.p.hi)) or (cost>arm.MAX_RATE).any():
            rec.update(status="rate_or_range",check_ms=self.check_s*1000,plan_ms=1000*(perf_counter()-tick))
            return rec,None,[]
        # Coarse sweep, then fine sampling of candidates. The independent engine audits
        # every integration interval, including rejected direct test cases.
        clear=np.inf
        points=[]
        q=self.state.q.copy()
        first=self.state.ctrl
        risk=False
        for cmd in u:
            nextq=self.state.q+(cmd-self.state.ctrl)
            steps=max(1,int(np.ceil(np.max(abs(nextq-q))/.008)))
            for w in range(1,steps+1):
                tcp,dist,collision,c,e=self.inspect(q+(nextq-q)*(w/steps))
                clear=min(clear,dist)
                risk|=bool(collision)
            points.append([*tcp,*c[-1],*(c[-1]-e[-1]),*(c[-1]+e[-1]),dist])
            q=nextq
        rec.update(check_ms=self.check_s*1000,checks=self.checks,clear_mm=clear*1000,
                   frames=len(u),path_m=np.linalg.norm(np.diff(np.vstack([self.tcp,np.array(points)[:,:3]]),
                   axis=0),axis=1).sum(),joint_rad=abs(np.diff(np.vstack([first,u]),axis=0)).sum(),
                   planned=int(not risk and clear>0),plan_ms=1000*(perf_counter()-tick))
        if risk or clear<=0:
            rec["status"]="self_table" if risk else "envelope"
        return rec,u,points


def separation(center,rotation,radius,xyz,half):
    """Signed separating-axis margin between a payload OBB and world-aligned obstacles."""
    world=np.eye(3)
    axes=np.vstack([world,rotation.T,np.cross(world[:,None,:],rotation.T[None,:,:]).reshape(-1,3)])
    length=np.linalg.norm(axes,axis=1)
    axes=axes[length>1e-9]/length[length>1e-9,None]
    return (abs((xyz-center)@axes.T)-half@abs(axes.T)-(abs(axes@rotation)@radius)).max(axis=1)


def proxy_cost(pl,commands):
    """Diagnostic payload-only approximations, common 30 Hz sample times. No added margins."""
    centers=pl.centers
    obstacles=pl.sizes-[.012,.012,0]
    cost=np.zeros(3)
    gaps=np.full(3,np.inf)
    for cmd in commands:
        q=pl.state.q+(cmd-pl.state.ctrl)
        _,c,e,_=pl.boxes(q)
        x=c[-1]
        R=pl.p.d.body("gripper").xmat.reshape(3,3)@pl.rotation
        start=perf_counter()
        ball=np.linalg.norm(np.maximum(abs(centers-x)-obstacles,0),axis=1)-np.linalg.norm(pl.half)
        t1=perf_counter()
        aabb=gap(c[-1:],e[-1:],centers,obstacles)
        t2=perf_counter()
        obb=separation(x,R,pl.half,centers,obstacles)
        end=perf_counter()
        cost+=np.diff([start,t1,t2,end])
        gaps=np.minimum(gaps,[ball.min(),aabb.min(),obb.min()])
    return {**dict(zip(("sphere_mm","aabb_mm","obb_mm"),gaps*1000)),
            **dict(zip(("sphere_ms","aabb_ms","obb_ms"),cost*1000))}
