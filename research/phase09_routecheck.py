"""Paired path experiment. Move only to an observed open pre-pose in the simulator."""
from time import perf_counter

import numpy as np
import phase09_prepose as geo
import phase09_routes as routes
from phase09_routes import fb
from phase09_reobserve import Table, policy, paths, trial, h, scene, select


def advance(t,u):
    assert abs(u[5]-h.obj.OPEN)<1e-9
    t.d.ctrl[t.ua]=u
    root=t.m.body("base").id
    for _ in range(h.obj.SUBSTEPS):
        t.mj.mj_step(t.m,t.d)
        if t.d.ncon and np.any(t.m.body_rootid[t.m.geom_bodyid[t.d.contact.geom]]==root):
            return "collision"
        if t.d.warning.number.any():
            return "warning"
    t.mj.mj_forward(t.m,t.d)
    return "ok"


def observe(t,r,model,layout,seed,name):
    items,sensor,_=select.observe_sequence(t,r,layout,seed,model,random=False)
    it,status=paths.view_gate(items,sensor,name)
    if it is None:
        return items,None,status
    obs=geo.instance(it,sensor[1],sensor[4],t.d.time,None)
    return items,obs,status


def main():
    t,model=Table(),policy.load()
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    robot=paths.old.robot_ids(t.m)
    audit,rows,trace=[],[],[]
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        import phase09_glasscheck
        phase09_glasscheck.run(t,r,model)
        for split,start,n in (("validation",1930000,2),("test",1940000,5)):
            for j,name in enumerate(("block","pen","yellow_tube","can","dark_case","brick","pink_bar","block_obstacle")):
                crowded=name.endswith("_obstacle")
                name=name.removesuffix("_obstacle")
                for i in range(n):
                    seed=start+100*j+i
                    rng=np.random.default_rng(seed)
                    xy=np.array([.18,.15])+rng.uniform(-.01,.01,2)
                    layout=[scene.prop(name,xy,i%7,rng.uniform(-1,1))]
                    if crowded:
                        layout.append(scene.prop("bottle",[.235,.068+i*.004],2))
                    for mode in ("cubic","quintic","search"):
                        key=dict(split=split,name=name,crowded=int(crowded),seed=seed,mode=mode)
                        items,obs,status=observe(t,r,model,layout,seed,name)
                        row=dict(**key,status=status,started=0,success=0,collision=0,wrong=0)
                        rows.append(row)
                        if obs is None:
                            continue
                        log=[]
                        start_plan=perf_counter()
                        u,c,why=routes.route(planner,fb.Robot.read(t),items,geo.proposals(obs),mode,log)
                        audit.extend(dict(**key,**a) for a in log)
                        row.update(status=why,plan_ms=(perf_counter()-start_plan)*1000,checks=len(log))
                        if u is None:
                            continue
                        row.update(started=1,**routes.limits(np.vstack([t.d.qpos[t.qa],u])))
                        origin=t.d.body(name).xpos.copy()
                        target=origin+[0,0,scene.cat.SIZES[name][0]*.0005+.05]
                        row["wrong"]=int(np.linalg.norm(obs.item.position[:2]-origin[:2])>.010)
                        prev=t.tcp()
                        ok=[]
                        for frame,cmd in enumerate(u):
                            result=advance(t,cmd)
                            if result!="ok":
                                row.update(status=result,collision=int(result=="collision"))
                                break
                            tcp,yaw=geo.pad_pose(t.d,t.pads)
                            delta=np.linalg.norm(tcp-target)*1000
                            shift=np.linalg.norm(origin-t.d.body(name).xpos)*1000
                            step=np.linalg.norm(prev-tcp)*1000
                            angle=abs(np.rad2deg(geo.wrap(yaw-c.yaw)))
                            gap=h.gap_distance(t.m,t.d,t.pads)*1000
                            clear=routes.clearance(t,items,robot)
                            trace.append(dict(**key,frame=frame,x=tcp[0],y=tcp[1],z=tcp[2],
                                error_mm=delta,yaw_error=angle,step_mm=step,gap_mm=gap,shift_mm=shift,
                                clearance_mm=clear))
                            ok.append(delta<=5 and angle<=10 and step<=1)
                            prev=tcp
                        if len(ok)==len(u):
                            group=trace[-len(u):]
                            row.update(final_mm=delta,angle=angle,duration=len(u)/30,
                                min_mm=min(a["clearance_mm"] for a in group),distance_mm=sum(a["step_mm"] for a in group),
                                success=int(not row["wrong"] and all(ok[-15:]) and all(
                                a["gap_mm"]>=30 and a["shift_mm"]<=2 for a in group)))
            print(split,len(rows),flush=True)
    h.write("routes.csv",rows)
    h.write("path_checks.csv",audit)
    h.write("route_trace.csv",trace)


if __name__=="__main__":
    main()
