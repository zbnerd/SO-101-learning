"""At the actual 68 mm entry boundary, compare Jacobian branches and pitch schedules off plant."""
from dataclasses import replace
from time import perf_counter
import json

import numpy as np
import torch
from phase09_fsm_task import arm,fb,cam
from phase09_pair_roll import Classical
from phase09_pair_roll import Record,measure,pack
from phase09_gates_probe import h, fixtures, layout, parallel, rig

ORIGINAL=arm.path


def arc(p,start,target,z,jaw,frames,pitch=0.,multistart=False,trace=None):
    """Same endpoints in XYZ, prescribed terminal approach tilt. No limits changed."""
    x0,axis=arm.pose(p,start)
    end=np.r_[target.xy+np.sign(np.cos(axis-target.yaw))*.0014*cam.geo.direction(target.yaw),z]
    q=start.copy()
    commands=[]
    for j,w in enumerate(arm.ramp(frames)):
        xyz=x0+w*(end-x0)
        desired=axis+w*cam.geo.wrap(target.yaw-axis)
        tilt=(1-w)*(np.pi/2-sum(start[1:4]))+w*pitch
        seeds=[q]
        if multistart:
            seeds.extend([start,(p.lo+p.hi)*.5,q*np.array([1,1,1,1,-1,1])])
        for k,init in enumerate(seeds):
            sol=arm.solve(p,init,xyz,desired,start[5]+w*(jaw-start[5]),tilt)
            if sol is not None:
                break
        if trace is not None:
            trace.append(dict(index=j,x=xyz[0],y=xyz[1],z=xyz[2],tilt=tilt,arm_seed=k,solved=int(sol is not None)))
        if sol is None:
            return None
        q=sol
        commands.append(q)
    return np.vstack([commands,np.tile(q,(8,1))])


def tests(a,state,goal,z,count):
    p=a.p
    jaw=arm.angle_for(p,min(.0394,goal.width+.009))
    rows=[]
    steps=[]
    for pitch,delta,theta,multi in [(0,0,0,False),(0,0,0,True),(.08,0,0,False),(.16,0,0,False),
                                   (.26,0,0,False),(.36,0,0,False),(0,-.008,0,False),(0,.008,0,False),
                                   (0,0,np.pi/2,False),(0,0,-np.pi/2,False),(0,0,np.pi,False)]:
        target=replace(goal,yaw=goal.yaw+theta)
        info=dict(seed=a.seed,pitch=pitch,dz=delta,theta=theta,restart=int(multi))
        trace=[]
        tic=perf_counter()
        u=arc(p,state.ctrl,target,z+delta,jaw,count,pitch,multi,trace)
        status=arm.preview(p,state,u,target,False)
        steps.extend(dict(**info,**x) for x in trace)
        rows.append(dict(**info,ok=int(status=="clear"),status=status,ms=1000*(perf_counter()-tic),
                         solved=sum(x["solved"] for x in trace),first_failure="" if u is not None else trace[-1]["index"],
                         travel=float(abs(np.diff(u,axis=0)).sum()) if u is not None else None))
    return rows,steps


def worker(idx):
    torch.set_num_threads(1)
    rows,evs,entry,steps=[],[],[],[]
    with rig() as args:
        t,r,p,model=args
        for x in [row for row in fixtures() if row["reason"]=="approach_ik"][idx::3]:
            a=Classical(*args,int(x["seed"]))
            a.connect("fsm","fsm",None,None,None)
            a.tape=Record(t,a)
            a.row,a.log={},[]
            captured=[]
            orig=a.grasp_segment
            def observe(stage,goal,z,count,log):
                if stage=="approach":
                    captured.append((fb.Robot.read(t),goal,z,count))
                return orig(stage,goal,z,count,log)
            a.grasp_segment=observe
            row,ev=measure(a,layout(x),x["group"],"entry")
            rows.append(row)
            evs.extend(ev)
            assert row["reason"]=="approach_ik" and len(captured)==1
            results,traces=tests(a,*captured[0])
            entry.extend(results)
            steps.extend(traces)
    if idx==0:
        (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,hz=600,shadow=True)))
    return rows,evs,entry,steps


if __name__=="__main__":
    parallel(worker,("trials","events","entry","steps"))
    pack()
