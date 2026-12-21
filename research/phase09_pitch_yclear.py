"""Post-hoc teacher channel only. Bound convex pair distances independently of mj_geomDistance."""
from itertools import combinations
from pathlib import Path
from copy import copy
import csv
import json
import numpy as np


def projection(vertices):
    """Nearest feasible convex combination. Enumerate faces to handle degenerate simplexes."""
    points=np.asarray(vertices)
    best=np.inf
    for n in range(1,min(len(points),4)+1):
        for idx in combinations(range(len(points)),n):
            q=points[list(idx)]
            if n==1:
                weights=np.ones(1)
            else:
                x=np.linalg.lstsq((q[1:]-q[0]).T,-q[0],rcond=None)[0]
                weights=np.r_[1-x.sum(),x]
                if np.min(weights)<-1e-10:
                    continue
                weights=np.maximum(weights,0)
                weights/=weights.sum()
            p=weights@q
            if p@p < best:
                best=p@p
                nearest=p
                support=list(q[weights>1e-12])
    return nearest,support


def interval(a,b,start,eps=1e-7):
    """Support plane gives a lower bound. A point of the Minkowski difference bounds above."""
    v=np.array(start,dtype=float)
    if np.linalg.norm(v)<1e-14:
        v=np.array([0.,0.,1.])
    simplex=[]
    lower=0.
    for iteration in range(1,129):
        e=v/np.linalg.norm(v)
        w=a(-e)-b(e)
        lower=max(lower,w@e)
        v,simplex=projection([*simplex,w])
        upper=np.linalg.norm(v)
        if upper-lower<=eps:
            break
    if not 0<=lower<=upper+1e-10 or not np.isfinite(upper):
        raise ArithmeticError((lower,upper))
    return lower,upper,iteration


def body_support(t,d,g):
    kind=t.mj.mjtGeom(int(t.m.geom_type[g])).name
    rot=d.geom_xmat[g].reshape(3,3)
    center=d.geom_xpos[g]
    dims=t.m.geom_size[g]
    if kind=="mjGEOM_MESH":
        idx=t.m.geom_dataid[g]
        i=t.m.mesh_vertadr[idx]
        pts=t.m.mesh_vert[i:i+t.m.mesh_vertnum[idx]].astype(float)

    def support(e):
        v=rot.T@e
        if kind=="mjGEOM_MESH":
            local=pts[np.argmax(pts@v)]
        elif kind=="mjGEOM_BOX":
            local=dims*np.sign(v)
        elif kind=="mjGEOM_CYLINDER":
            r=max(1e-30,np.linalg.norm(v[:2]))
            local=np.r_[dims[0]*v[:2]/r,dims[1]*np.sign(v[2])]
        elif kind=="mjGEOM_CAPSULE":
            local=v*dims[0]+[0,0,dims[1]*np.sign(v[2])]
        elif kind=="mjGEOM_SPHERE":
            local=v*dims[0]
        elif kind=="mjGEOM_ELLIPSOID":
            local=v*dims**2/np.linalg.norm(v*dims)
        else:
            raise ValueError(kind)
        return center+rot@local
    return support


def verify(t,shape,q):
    from phase09_sight_motion import fb
    m=t.m
    d=copy(t.d)
    d.qpos[t.qa]=q
    t.mj.mj_fwdPosition(m,d)
    ids=fb.old.robot_ids(m)
    links=ids[m.geom_bodyid[ids]!=m.body("base").id]
    env=[int(i) for obj in ("block",shape) for i in t.geoms[obj] if m.geom_contype[i] or m.geom_conaffinity[i]]
    c=[x.dist for x in d.contact if (x.geom1 in links and x.geom2 in env) or
       (x.geom2 in links and x.geom1 in env)]
    bounds=[]
    for a in links:
        for b in env:
            lower=np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b])-m.geom_rbound[a]-m.geom_rbound[b]
            bounds.append((lower,int(a),b))
    best=np.inf
    minimum=np.inf
    calls=iterations=0
    raw=np.inf
    zeros=contradictions=0
    bodies={g:body_support(t,d,g) for g in [*links,*env]}
    for bound,a,b in sorted(bounds):
        original=t.mj.mj_geomDistance(m,d,a,b,2.,None)
        raw=min(raw,original)
        zeros+=int(original==0.)
        if bound>best+1e-7:
            contradictions+=int(original==0. and bound>1e-6)
            continue
        lo,hi,it=interval(bodies[a],bodies[b],d.geom_xpos[a]-d.geom_xpos[b])
        contradictions+=int(original==0. and lo>1e-6)
        calls+=1
        iterations+=it
        minimum=min(minimum,lo)
        if hi<best:
            best=hi
            first=a,b
    status=("penetration" if c and min(c)<0 else "above_margin" if minimum>.008+1e-7 else
            "within_margin" if best<=.008 else "uncertain")
    return dict(status=status,minimum_mm=minimum*1000,upper_mm=best*1000,
                geom=first[0],other=first[1],link=m.body(int(m.geom_bodyid[first[0]])).name,
                pairs=len(bounds),checked=calls,iterations=iterations,contact_count=len(c),
                contact_mm=min(c)*1000 if c else None,raw_mm=raw*1000,zeros=zeros,contradictions=contradictions)


def main():
    from phase09_gates_probe import h, rig, layout, cam
    rows=[]
    with rig() as (t,_,_,_):
        with Path("clearance_cases.csv").open() as f:
            for item in csv.DictReader(f):
                scene=layout(item)
                seed=int(item["seed"])
                t.configure(seed,False)
                t.place(scene.props(cam.scene.prop))
                data=verify(t,scene.shape,json.loads(item["inspected_q"]))
                assert t.d.time==0.
                rows.append(dict(**item,**data,dispatch=0))
    h.write("clearance_posthoc.csv",rows)
    print("Isolated clearance checks",len(rows),flush=True)


if __name__=="__main__":
    main()
