"""Original commands only. Compute geometric counterfactuals after the rollout on separate data."""
from copy import copy,deepcopy
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import phase09_compare as compare
import phase09_routes as route
import phase09_sight_motion as motion
from phase09_gates_probe import fixtures, layout, parallel, rig, cam, h
from phase09_pair_roll import Classical,Record,measure,pack
from phase09_sight_task import Sight
from phase09_carry_plan import gap,trajectory
from phase09_feedback import old


def prm(start,goal,edge,rng,lo,hi,budget=64):
    """Finite roadmap, length shortest path followed by collision-tested shortcutting."""
    from scipy.sparse.csgraph import dijkstra
    points=np.vstack((start,goal,rng.uniform(lo,hi,(budget,6))))
    points[:,5]=start[5]
    d=np.linalg.norm(points[:,None]-points[None,:],axis=2)
    graph=np.zeros_like(d)
    for i,point in enumerate(points):
        for j in d[i].argsort()[1:6]:
            if not graph[i,j] and edge(point,points[j]) and edge(points[j],point):
                graph[i,j]=graph[j,i]=d[i,j]
    cost,prev=dijkstra(graph,indices=0,return_predecessors=True)
    if not np.isfinite(cost[1]):
        return None
    chain=[1]
    while chain[-1]:
        chain.append(prev[chain[-1]])
    line=points[chain[::-1]]
    out=[]
    i=0
    while i<len(line)-1:
        i=next(j for j in range(len(line)-1,i,-1) if edge(line[i],line[j]))
        out.append(line[i])
    return out


def vertices(m,g):
    idx=int(m.geom_dataid[g])
    if idx>=0 and int(m.geom_type[g])==7:
        start=m.mesh_vertadr[idx]
        return m.mesh_vert[start:start+m.mesh_vertnum[idx]].astype(float)
    center,half=m.geom_aabb[g].reshape(2,3)
    return center+(np.indices((2,2,2)).reshape(3,-1).T*2-1)*half


def methods(t,d,robot,b,stage,idx,targets):
    """Distances to bin only. Keep the XY and vertical constraints separate."""
    m=t.m
    tic=perf_counter()
    bounds=m.geom_aabb[robot]
    rot=d.geom_xmat[robot].reshape(-1,3,3)
    centers=d.geom_xpos[robot]+np.einsum("ijk,ik->ij",rot,bounds[:,:3])
    half=bounds[:,3:]
    ext=np.einsum("ijk,ik->ij",np.abs(rot),half)
    axes,width=motion.support(b)
    pad=.012
    z=b.height
    margin=.008 if stage=="approach" else .008+b.uncertainty+.002
    radius=np.linalg.norm(b.outer)/2 if stage=="approach" or b.name=="square_bin" else max(b.outer)/2
    low=centers[:,2]-ext[:,2]-z-margin
    broad=np.maximum((abs(centers[:,:2]-b.center)-ext[:,:2]-radius-pad).max(1),low)
    pro=(centers[:,:2]-b.center)@axes
    results={}
    def log(name,dist,now):
        j=dist.argmin()
        g=robot[j]
        results[name]=dict(seed=idx,stage=stage,method=name,mm=float(1000*dist[j]),geom=g,
                           link=m.body(int(m.geom_bodyid[g])).name,obstacle=b.name,ms=1000*(perf_counter()-now),
                           veto=int(dist[j]<=0),x=centers[j,0],y=centers[j,1],z=centers[j,2])
    log("disc_AABB",broad,tic)
    tic=perf_counter()
    proj=np.einsum("gij,ik->gjk",rot[:,:2],axes)
    proj_radius=(abs(proj)*half[:,:,None]).sum(1)
    log("OBB",np.maximum(low,(pro-proj_radius-width-pad).max(1)),tic)
    tic=perf_counter()
    j=half.argmax(1)
    major=half[np.arange(len(j)),j]
    rad=np.sqrt(np.maximum(0,(half**2).sum(1)-major**2))
    reach=major[:,None]*abs(proj[np.arange(len(j)),j])+rad[:,None]
    caplow=centers[:,2]-abs(rot[np.arange(len(j)),2,j])*major-rad-z-margin
    log("capsule",np.maximum(caplow,(pro-reach-width-pad).max(1)),tic)
    tic=perf_counter()
    hull=[]
    for g in robot:
        pts=vertices(m,g)@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        hull.append(max(pts[:,2].min()-z-margin,(((pts[:,:2]-b.center)@axes).min(0)-width-pad).max()))
    log("convex",np.asarray(hull),tic)
    for name in ("geom","broad_narrow"):
        tic=perf_counter()
        dist=np.full(len(robot),np.inf)
        for i in np.argsort(broad):
            if name=="broad_narrow" and broad[i]>0:
                continue
            dist[i]=min(t.mj.mj_geomDistance(m,d,int(robot[i]),int(k),1.,None) for k in targets)
        if np.isfinite(dist).any():
            log(name,dist-max(margin,pad),tic)
            results[name]["raw_mm"]=1000*dist.min()
    for line in results.values():
        line.update(pad_xy_mm=pad*1000,pad_z_mm=margin*1000,radius_mm=radius*1000,
                    excess_mm=(radius-max(b.outer)/2)*1000,uncertainty_mm=b.uncertainty*1000)
    return list(results.values())


def score_path(t,qseq,b,seed,stage):
    """Read-only FK at 600 Hz. Distance to actual bin geometry, never a dispatch certificate."""
    d=copy(t.d)
    ids=old.robot_ids(t.m)
    targets=t.geoms[b.name]
    tick=perf_counter()
    best=1.
    first=None
    log=[]
    for i,q in enumerate(qseq):
        d.qpos[t.qa]=q
        t.mj.mj_fwdPosition(t.m,d)
        # Safe lower bound by the enclosing geom radii, independent of the vision boxes.
        bound=np.linalg.norm(d.geom_xpos[ids,None]-d.geom_xpos[targets],axis=2)
        bound-=t.m.geom_rbound[ids,None]+t.m.geom_rbound[targets]
        for a,k in zip(*np.nonzero(bound<max(.012,best))):
            g=int(ids[a])
            j=int(targets[k])
            v=t.mj.mj_geomDistance(t.m,d,g,j,1.,None)
            if v<best:
                best=v
                link=t.m.body(int(t.m.geom_bodyid[g])).name
                sample=i
            if v<=.012 and first is None:
                first=i
        if i==0:
            log=methods(t,d,ids,b,stage,seed,targets)
    for row in log:
        row.update(min_geom_mm=1000*best,min_link=link,min_s=sample/600,first_12mm_s="" if first is None else first/600,
                   poses=len(qseq),sweep_ms=1000*(perf_counter()-tick))
    return log


def probe_ik(seed,p,state,items,candidates,b,geometry):
    out=[]
    for rank,c in enumerate([x for x in candidates if x.reason=="ready"]):
        for tilt,dz,spin in ((.16,0,0),(.26,0,0),(.36,0,0),(.16,-.01,0),(.26,.01,0),(.16,0,np.pi)):
            x=deepcopy(c)
            x.q=None
            x.pre[2]+=dz
            x.yaw+=spin
            tic=perf_counter()
            ok=motion.alternative(p,state,x,tilt)
            reason="ik"
            extra={}
            if ok:
                u=route.curve(state,[x.q],True)
                reason=motion.refined_gate(b,p,state,u,items)
                extra=dict(roll=x.q[4],margin_rad=min(np.minimum(x.q[:5]-p.lo[:5],p.hi[:5]-x.q[:5])),
                           joint_rad=abs(np.diff(np.vstack([state.q,u]),axis=0)).sum(),frames=len(u),
                           **route.limits(np.vstack([state.q,u])))
            out.append(dict(seed=seed,rank=rank,pitch=tilt,dz=dz,yaw=x.yaw,ik=int(ok),status=reason,
                            ms=1000*(perf_counter()-tic),**extra))
    return out


def path_tests(t,pl,seed,geometry):
    out=[]
    saved=pl.goal_xy.copy()
    for method,dz,offset in (("B",0,0),("A",0,0),("C",0,0),("D",0,0),("R192",0,0),("PRM",0,0),
                             ("B",70,0),("B",0,-.008),("B",0,.008)):
        pl.goal_xy=saved+[offset,0.]
        algo=motion.connect
        if method=="R192":
            algo=lambda *a: motion.connect(*a,budget=192)
        if method=="PRM":
            algo=prm
        with patch.object(motion.carry,"connect",algo):
            detail,u,points=pl.generate("D" if method in ("R192","PRM") else method,seed,dz)
        row=dict(detail,seed=seed,method=method,offset=offset,objects=len(pl.obstacles))
        goal=pl.waypoints("A",dz,seed)[0]
        for where,q in (("start",pl.state.q),("goal",goal[0] if goal else None)):
            if q is None:
                continue
            _,low,contact,c,e=pl.inspect(q)
            row[where+"_mm"]=low*1000
            row[where+"_valid"]=int(low>0 and not contact)
            if where=="start" and pl.obstacles:
                row["obs_payload_mm"]=1000*min(np.linalg.norm(xy-c[-1,:2]) for xy,_,_ in pl.obstacles)
        if method=="B" and not dz and not offset and u is not None:
            q=np.vstack([pl.state.q,pl.state.q+u-pl.state.ctrl])
            path=np.vstack([q[0],np.concatenate([np.linspace(a,b,21)[1:] for a,b in zip(q,q[1:])])])
            geometry.extend(score_path(t,path,pl.bin,seed,"carry"))
            for i,s in enumerate(path):
                tcp,low,contact,c,e=pl.inspect(s)
                if low<=0 or contact:
                    dist=gap(c,e,pl.centers,pl.sizes)
                    dist[:-1]-=pl.pad_margin
                    dist[-1]-=pl.payload_margin
                    j,k=np.unravel_index(dist.argmin(),dist.shape)
                    link="payload" if j==len(c)-1 else pl.p.m.body(int(pl.p.m.geom_bodyid[pl.robot[j]])).name
                    row.update(first_s=i/600,first_link=link,first_obstacle="external" if k else pl.bin.name,
                               margin_mm=low*1000,px=c[j,0],py=c[j,1],pz=c[j,2],
                               pad_mm=1000*pl.pad_margin,payload_mm=1000*pl.payload_margin)
                    break
        out.append(row)
    pl.goal_xy=saved
    return out


def worker(index):
    torch.set_num_threads(1)
    rows,events,geometry,ik,plans=[],[],[],[],[]
    cases=[x for x in fixtures() if x["reason"] in ("approach_initial_interference","approach_ik","plan_budget","no_free_patch","horizon")]
    with rig() as args:
        t,r,p,model=args
        for x in cases[index::3]:
            s=int(x["seed"])
            for horizon in ([30,45,60] if x["reason"]=="horizon" else [30]):
                a=Classical(*args,s)
                a.connect("fsm","fsm",None,None,None)
                a.tape=Record(t,a)
                a.row,a.log={},[]
                original=cam.route
                store=[]
                def capture(p,state,items,candidates):
                    store.append((state,deepcopy(items),deepcopy(candidates)))
                    return original(p,state,items,candidates)
                with patch.object(cam,"route",capture),patch.object(compare,"LIMIT",30*horizon):
                    row,ev=measure(a,layout(x),x["group"],"path"+str(horizon))
                row.update(expected=x["reason"],horizon=horizon)
                rows.append(row)
                events.extend(ev)
                if x["reason"].startswith("approach_") and store:
                    state,items,options=store[0]
                    original_out=original(p,state,items,deepcopy(options))
                    log=[]
                    u,_,why=motion.approach(original,log,a.first,p,state,items,deepcopy(options))
                    row.update(baseline=original_out[-1],refined=why,approved=int(u is not None))
                    if x["reason"]=="approach_ik":
                        ik.extend(probe_ik(s,p,state,items,options,a.first,geometry))
                    else:
                        path=[state.q]
                        if u is not None:
                            path.extend(np.concatenate([np.linspace(start,end,21)[1:] for start,end in zip(np.vstack([state.q,u]),u)]))
                        geometry.extend(score_path(t,path,a.first,s,"approach"))
                if x["reason"]=="plan_budget" and a.guard.instance is not None:
                    plans.extend(path_tests(t,a.guard.instance,s,geometry))
        for s in (3141007,3141009,3141011,3141013)[index::3]:
            a=Sight(args,s,"E")
            from phase09_sight_protocol import layout as legacy
            row,ev=measure(a,legacy("narrow",s),"narrow","legacyE")
            rows.append(dict(row,expected="lower_link",horizon=30))
            events.extend(ev)
        (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,dt=t.m.opt.timestep,numpy=np.__version__))) if index==0 else None
    return rows,events,geometry,ik,plans


if __name__=="__main__":
    parallel(worker,("trials","events","geometry","ik","plans"))
    pack()
