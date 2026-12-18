"""Independent 9k occlusion check. Never alter the original test or send a carry command."""
import numpy as np

from phase09_carry_stability import rig
from phase09_carry_bin import session,layout,observe,consistent,score
from phase09_lift import h


def hidden_rays(packet,b):
    """Count pixels of the estimated rim footprint intercepted by the empty-arm reference."""
    if b is None:
        return None
    data,reference=packet
    depth,cam=data["top"]
    rows,cols=np.indices(depth.shape)
    rays=cam.rays(np.c_[cols.ravel(),rows.ravel()]).reshape(*depth.shape,3)
    distance=(b.height-cam.origin[2])/rays[:,:,2]
    xy=cam.origin[:2]+rays[:,:,:2]*distance[...,None]-b.center
    c,s=np.cos(b.yaw),np.sin(b.yaw)
    xy=xy@np.array([[c,-s],[s,c]])
    if b.name=="round_bin":
        inside=np.linalg.norm(xy,axis=2)<=b.outer[0]/2+b.uncertainty
    else:
        inside=(np.abs(xy)<=b.outer/2+b.uncertainty).all(axis=2)
    empty=reference["top"]
    if not inside.any() or not np.isfinite(empty[inside]).all():
        return None
    return int(np.sum(inside & (empty<distance)))


def assess(seed,case,specs,first,packet,b,reason):
    n=hidden_rays(packet,b)
    visible=consistent(first,b)
    return dict(seed=seed,case=case,old=int(visible),hidden=n,guarded=int(visible and n==0),
                **score(specs,b,reason))


def study():
    rows=[]
    # The gate is fixed before both splits. Zero intercepted rays including the safety margin.
    with rig() as (t,r,p,model):
        for i in range(24):
            split="validation" if i<4 else "independent"
            seed=2561000+i
            kind=("round_bin","square_bin")[i%2]
            specs=layout(seed,kind)
            t.configure(seed,False)
            t.place(specs)
            _,(first,_)=observe(t,r,seed,0)
            for case,angle in (("clear",0.),("edge",.8),("overlap",.99)):
                t.configure(seed,False)
                t.d.qpos[t.qa[0]]=angle
                t.place(specs)
                packet,(b,why)=observe(t,r,seed,1)
                rows.append(dict(split=split,**assess(seed,case,specs,first,packet,b,why)))
            if i<2 or i>=18:
                row,res=session(t,r,p,model,seed,kind,"E")
                if res:
                    a,b,packet,_,_=res
                    x=assess(seed,"hold",specs,a,packet,b,b.status)
                else:
                    x=dict(seed=seed,case="hold",old=0,guarded=0,reason=row["status"],truth=kind)
                rows.append(dict(split=split,qualified=row["qualified"],hold=row["hold"],**x))
            print(split,seed,flush=True)
    h.write("visibility.csv",rows)


def boundary():
    """Fixed sensor rule; separate image labels measure lost silhouette pixels after decisions."""
    rows=[]
    with rig() as (t,r,_,_):
        for seed in [2551007,*range(2571000,2571012)]:
            kind=("round_bin","square_bin")[seed%2]
            specs=layout(seed,kind)
            t.configure(seed,False)
            t.place(specs)
            _,(first,_)=observe(t,r,seed,0)
            original=t.label(r,kind)
            assert original.sum()>650
            for k in range(13):
                angle=(60+2*k)/100
                t.configure(seed,False)
                t.d.qpos[t.qa[0]]=angle
                t.place(specs)
                packet,(b,reason)=observe(t,r,seed,1)
                row=assess(seed,"edge",specs,first,packet,b,reason)
                lost=int((original & ~t.label(r,kind)).sum())
                rows.append(dict(**row,angle=angle,missing_pixels=lost,covered=int(lost>0),
                                 split="regression" if seed==2551007 else "independent"))
    h.write("boundary.csv",rows)
