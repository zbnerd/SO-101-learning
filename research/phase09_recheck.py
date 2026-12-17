"""Second calibrated camera versus the same 2-pixel exclusion band. Finite detour test."""
from time import perf_counter

import numpy as np
import phase09_prepose as geo
from phase09_routes import fb, route
from phase09_reobserve import Table, h, scene, policy, paths, trial, detect
from phase09_routecheck import advance


def read(t,r,model,seed,name,offset):
    # Fixed installation offset. No pose changes of the robot or resetting of the running scene.
    t.m.cam_pos[t.top]=t.pos+np.r_[offset,0.]
    t.mj.mj_forward(t.m,t.d)
    tracker=policy.Tracker()
    for f in range(3):
        data,refs=t.snapshot(r,seed,f)
        items,orphan=detect(data,refs,model)
        tracker.update(items)
    target,status=policy.choose(items,name)
    if orphan:
        status="orphan"
    elif any(o.status!="visible" or o.uncertainty_mm is None for o in items):
        status="uncertain_scene"
    obs=geo.instance(target,*data["top"],float(t.d.time),None) if status=="allow" else None
    return items,obs,status


def attempt(t,r,planner,model,seed,name,layout,offset,dynamic,trace):
    t.configure(seed,False)
    t.place(layout)
    initial=t.d.body(name).xpos.copy()
    if dynamic:
        # An object appears after the first short leg. Invalidate on measured foreground change.
        items,obs,reason=read(t,r,model,seed,name,[0,0])
        if obs is None:
            return dict(status=reason)
        first,_,_=route(planner,fb.Robot.read(t),items,geo.proposals(obs))
        if first is None:
            return dict(status="no_prefix")
        for u in first[:4]:
            assert advance(t,u)=="ok"
        new=t.d.joint("bottle_free")
        new.qpos[:]=[.225,.082,.038,1,0,0,0]
        new.qvel[:]=0
        t.mj.mj_forward(t.m,t.d)
    tick=perf_counter()
    items,obs,status=read(t,r,model,seed,name,offset)
    result=dict(status=status,seen="|".join(i.class_name for i in items),reobserve_ms=1000*(perf_counter()-tick))
    if dynamic and len(items)==1:
        return dict(**result,decision="no_change_evidence")
    if obs is None:
        return result
    options=geo.proposals(obs)
    result.update(pose=int(any(c.reason=="ready" for c in options)),position_mm=1000*np.linalg.norm(
        obs.item.position[:2]-initial[:2]))
    if name!="block":
        return result
    state=fb.Robot.read(t)
    checks=[]
    cmds,choice,why=route(planner,state,items,options,audit=checks)
    result.update(decision=why,attempts=len(checks),direct=checks[0]["status"] if checks else "none")
    if cmds is None:
        return result
    # Recheck the current start and the approved route before resuming.
    if fb.safe(planner,fb.Robot.read(t),cmds,items)!="clear":
        return dict(result,decision="invalidated")
    ok=[]
    result.update(wrong=int(result["position_mm"]>10),collision=0)
    prior=t.tcp()
    for frame,u in enumerate(cmds):
        step=advance(t,u)
        if step!="ok":
            return dict(result,decision=step,collision=int(step=="collision"))
        tcp,yaw=geo.pad_pose(t.d,t.pads)
        step_mm=1000*np.linalg.norm(tcp-prior)
        prior=tcp
        err=np.linalg.norm(tcp-initial-[0,0,.064])*1000
        ok.append(err<=5 and abs(geo.wrap(yaw-choice.yaw))<np.deg2rad(10) and step_mm<=1)
        trace.append(dict(seed=seed,dy=offset[1],frame=frame,style=why,x=tcp[0],y=tcp[1],z=tcp[2],
                          err_mm=err,gap_mm=h.gap_distance(t.m,t.d,t.pads)*1000,
                          shift_mm=1000*np.linalg.norm(initial-t.d.body(name).xpos)))
    result.update(stop=int(not result["wrong"] and all(ok[-15:]) and all(
        p["gap_mm"]>=30 and p["shift_mm"]<=2 for p in trace[-len(cmds):])))
    return result


def main():
    t,model=Table(),policy.load()
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    rows,trace=[],[]
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        for split,start,angles in (("validation",2030000,[15,75]),("test",2040000,[0,30,45,60,90])):
            for j,case in enumerate(("glasses","pen","static","dynamic")):
                for i,deg in enumerate(angles):
                    name=case if j<2 else "block"
                    seed=start+100*j+i
                    xy=[.18,.14] if j<2 else [.161,.17]
                    layout=[scene.prop(name,xy,0,np.deg2rad(deg))]
                    if case=="static":
                        layout.append(scene.prop("bottle",[.225,.070+.005*i],1))
                    for dy in (0.,.29):
                        result=attempt(t,r,planner,model,seed,name,layout,[0,dy],case=="dynamic",trace)
                        rows.append(dict(split=split,case=case,seed=seed,deg=deg,dy=dy,**result))
            print(split,len(rows),flush=True)
    h.write("recheck.csv",rows)
    if trace:
        h.write("detours.csv",trace)


if __name__=="__main__":
    main()
