"""Kaggle only. Fit sensitivities on a copy of the first failed IK subproblem.
The only new physical path here has exactly the original solver, with a different pitch target.
"""
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import least_squares
from phase09_gates_entry import arc, ORIGINAL, fb, arm, cam
from phase09_gates_probe import fixtures,layout,h,parallel,rig
from phase09_pair_roll import Classical,Record,measure,pack


def encode(q):
    return "|".join(f"{v:.10g}" for v in q)


def fit(p,start,xyz,yaw,jaw,tilt,free=False,reverse=False):
    lo,hi=p.lo[:5]+.001,p.hi[:5]-.001
    def error(x):
        pos,axis=arm.pose(p,np.r_[x,jaw])
        return np.r_[pos-xyz,.07*cam.geo.wrap(axis-yaw,2*np.pi if reverse else np.pi),
                     .1*(sum(x[1:4])-np.pi/2+tilt)]
    sol=least_squares(lambda x:error(x)[:4 if free else 5],np.clip(start[:5],lo,hi),
                      bounds=(lo,hi),gtol=1e-10,max_nfev=24)
    q=np.r_[sol.x,jaw]
    err=error(sol.x)
    sig=np.linalg.svd(sol.jac,compute_uv=False)
    return q,dict(xyz_mm=1000*np.linalg.norm(err[:3]),pitch_deg=abs(np.degrees(err[4]/.10)),
                  axis_deg=abs(np.degrees(err[3]/.07)),limit_rad=min(np.minimum(sol.x-p.lo[:5],p.hi[:5]-sol.x)),
                  closest_joint=np.argmin(np.minimum(sol.x-p.lo[:5],p.hi[:5]-sol.x)),singular=encode(sig),
                  sigma=sig.min(),manip=np.prod(sig),rows=len(sig),wrist_rad=q[4],q=encode(q),
                  contact_free=int(not p.d.ncon))


def passes(row,x=.5,p=np.degrees(.005),a=np.degrees(.0005/.07)):
    return int(row["xyz_mm"]<=x and row["pitch_deg"]<=p and row["axis_deg"]<=a)


def sweep(p,state,goal,seed):
    start=state.ctrl
    tcp,axis=arm.pose(p,start)
    jaw=arm.angle_for(p,min(.0394,goal.width+.009))
    point=np.r_[goal.xy+np.sign(np.cos(axis-goal.yaw))*.0014*cam.geo.direction(goal.yaw),.068]
    q=start.copy()
    for i,f in enumerate(arm.ramp(32)):
        xyz=tcp+f*(point-tcp)
        yaw=axis+f*cam.geo.wrap(goal.yaw-axis)
        j=start[5]+f*(jaw-start[5])
        tilt=(1-f)*(np.pi/2-sum(start[1:4]))
        nxt=arm.solve(p,q,xyz,yaw,j,tilt)
        if nxt is None or i==31:
            break
        q=nxt
    common=dict(seed=seed,index=i,x=xyz[0],y=xyz[1],z=xyz[2],axis_est=goal.yaw,axis_cmd=yaw,
                wrist_start=start[4],radius=np.linalg.norm(goal.xy),azimuth=np.arctan2(goal.xy[1],goal.xy[0]))
    tests=[]
    for mode in "AEFGH":
        seeds=[q] if mode not in "FH" else [q,start,(p.lo+p.hi)/2,q*[1,1,1,1,-1,1]]
        for value in ([0,.08,.16,.26,.36] if mode in "EH" else [0]):
            for k,init in enumerate(seeds):
                tic=perf_counter()
                cmd,diag=fit(p,init,xyz,yaw,j,tilt+f*value,mode=="G")
                dt=1000*(perf_counter()-tic)
                base=dict(**common,**diag,ms=dt,tilt=value,init=k,strict_fit=passes(diag))
                tests.append(dict(**base,mode=mode,candidate=passes(diag),threshold="default"))
                if mode=="A":
                    for name,changes in (("B",(1,2,3)),("C",(1,3,5,10)),("D",(1,3,5,10))):
                        for limit in changes:
                            allow=passes(diag,**{dict(B="x",C="p",D="a")[name]:limit})
                            tests.append(dict(**base,mode=name,candidate=allow,threshold=limit))
    return tests


def radius_grid(p):
    # Independent, crossed task targets. These are not rolled out or used as observations.
    out=[]
    for radius in (.23,.25,.259,.265,.275):
        for az in (-1.25,-.75,0,.75,1.25):
            xyz=np.r_[radius*cam.geo.direction(az),.068]
            for axis in (0.,np.pi/2,np.pi,-np.pi/2):
                for pitch in (0.,.08,.16):
                    start=np.array([-az,-.35,.35,1.25,cam.geo.wrap(axis+az,2*np.pi),.4])
                    q,diag=fit(p,start,xyz,axis,.4,pitch,reverse=True)
                    out.append(dict(radius=radius,azimuth=az,axis=axis,pitch=pitch,solved=passes(diag),**diag))
    return out


def worker(index):
    torch.set_num_threads(1)
    runs,events,test,detail,grid=[],[],[],[],[]
    with rig() as args:
        t,r,p,model=args
        for x in [a for a in fixtures() if a['reason']=='approach_ik' or a['seed']=='3802026'][index::3]:
            s=int(x['seed'])
            agent=Classical(*args,s)
            agent.connect('fsm','fsm',None,None,None)
            agent.tape=Record(t,agent)
            agent.row,agent.log={},[]
            cached=[]
            def alt(p,start,target,z,jaw,frames,bias=.0014):
                state=fb.Robot.read(t)
                u=ORIGINAL(p,start,target,z,jaw,frames,bias)
                if z==.068 and frames==32:
                    cached.append((state,target))
                    if u is None:
                        u=arc(p,start,target,z,jaw,frames,.08)
                detail.append(dict(seed=s,z=z,n=frames,wrist=start[4],axis=target.yaw,
                                   solved=int(u is not None),final=encode(u[-1]) if u is not None else ''))
                return u
            with patch.object(arm,'path',alt):
                row,ev=measure(agent,layout(x),x['group'],'pitch08')
            runs.append(row)
            events.extend(ev)
            if cached:
                test.extend(sweep(p,*cached[0],s))
        if not index:
            grid=radius_grid(p)
            (h.OUT/'runtime.json').write_text(json.dumps(dict(mujoco=t.mj.__version__,sampling="30/600",
                     fit_only="B C D F G H",fallback_pitch=.08)))
    return runs,events,test,detail,grid


if __name__=='__main__':
    parallel(worker,("trials","events","fit","commands","grid"))
    pack()
