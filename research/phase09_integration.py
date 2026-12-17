"""Kaggle CPU. Comparison up to open pre-grasp only. Labels confined to fixture and scores."""
import json
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from phase09_reobserve import Table, policy, paths, trial, h, scene
from phase09_routecheck import advance
import phase09_preflight as servo
from phase09_preflight import fb, geo, route

EVENT={"early":6,"middle":18,"late":30,"turn":18,"pen_turn":18,"combined":18}


def perturb(t,name,case):
    q=t.d.joint(name+"_free")
    if case not in ("turn","pen_turn"):
        q.qpos[0]+=.012
    if case in ("turn","pen_turn","combined"):
        rotation=Rotation.from_euler("z",22,degrees=True)*Rotation.from_quat(np.roll(q.qpos[3:],-1))
        q.qpos[3:]=np.roll(rotation.as_quat(),1)
    t.mj.mj_forward(t.m,t.d)


def run(t,r,model,planner,key,record):
    name,case,seed,method=map(key.get,("name","case","seed","method"))
    rng=np.random.default_rng(seed)
    xy=np.array([.178,.15])+rng.uniform(-.005,.005,2)
    layout=[scene.prop(name,xy,0,np.deg2rad(30 if name=="pen" else 0))]
    if case=="bin":
        layout.append(scene.prop("round_bin",[.145,-.18],1))
    t.configure(seed,False)
    t.place(layout)
    before=perf_counter()
    obs,objects,why=servo.initial(t,r,model,seed,name)
    scores=dict(**key,started=0,status=why,wrong=0,collision=0,success=0,
                corrections=0,observations=0,confirmed=0,stops=0)
    trace,events,movie=[],[],[]
    if obs is None or (case=="bin" and not any(o.role=="destination" for o in objects)):
        scores.update(status=why if obs is None else "destination")
        return scores,trace,events,movie
    u,c,why=route(planner,fb.Robot.read(t),objects,geo.proposals(obs))
    if u is None:
        scores.update(status=why)
        return scores,trace,events,movie
    scores["started"]=1
    scores["status"]="moving"
    # Truth used only for post-command diagnostics.
    origin=t.d.body(name).xpos.copy()
    scores["wrong"]=int(np.linalg.norm(obs.item.position[:2]-origin[:2])>.01)
    prev=t.tcp()
    stopping=False
    for frame in range(150):
        if not len(u):
            scores["status"]="hold" if stopping else "finished"
            break
        if frame==EVENT.get(case):
            perturb(t,name,case)
            origin=t.d.body(name).xpos.copy()
        if not stopping and method=="pbvs" and frame and frame%6==0:
            tick=perf_counter()
            seen,camera=servo.refresh(t,r,model,seed,frame,obs,objects)
            ms=(perf_counter()-tick)*1000
            scores["observations"]+=1
            why="lost"
            if seen is not None:
                scores["confirmed"]+=1
                candidate_scene=[seen.item if a.object_id==obs.item.object_id else a for a in objects]
                state=fb.Robot.read(t)
                revision,goal,why=servo.revise(planner,state,c,seen,candidate_scene)
                if why=="keep":
                    # A small measured change still invalidates an unsafe trajectory.
                    if fb.safe(planner,state,u,candidate_scene)!="clear":
                        why="unsafe"
                elif revision is not None:
                    check=servo.watch.ready(frame,frame,perf_counter()-tick,state,fb.Robot.read(t),1,1)
                    if check!="ok" or scores["corrections"]>=2:
                        why="expired"
                    else:
                        u,c=revision,goal
                        scores["corrections"]+=1
                        why="replan"
                if why in ("keep","replan"):
                    objects=candidate_scene
                    obs=seen
            events.append(dict(**key,frame=frame,camera=camera,decision=why,ms=ms,
                               total_ms=(perf_counter()-tick)*1000,active=len(u),
                               x=obs.item.position[0],y=obs.item.position[1],yaw=c.yaw))
            if why not in ("keep","replan"):
                scores["stops"]=1
                stopping=True
                u=servo.brake(planner,t,objects)
                if u is None:
                    scores["status"]="freeze"
                    break
        cmd,u=u[0],u[1:]
        step=advance(t,cmd)
        if step!="ok":
            scores.update(status=step,collision=int(step=="collision"))
            break
        tcp,yaw=geo.pad_pose(t.d,t.pads)
        xyz=t.d.body(name).xpos
        roll=Rotation.from_matrix(t.d.body(name).xmat.reshape(3,3)).as_euler("zyx")[0]
        expected=roll+(np.pi/2 if name=="pen" else 0)
        err=np.linalg.norm(tcp-xyz-[0,0,.05+.0005*scene.cat.SIZES[name][0]])*1000
        angle=np.rad2deg(abs(geo.wrap(yaw-expected,np.pi/2 if name=="block" else np.pi)))
        trace.append(dict(**key,frame=frame,sim_s=t.d.time,x=tcp[0],y=tcp[1],z=tcp[2],
                          estimate_x=obs.item.position[0],estimate_y=obs.item.position[1],
                          object_x=xyz[0],object_y=xyz[1],object_yaw=roll,yaw=yaw,wrist=t.d.qpos[t.qa[4]],
                          step_mm=np.linalg.norm(tcp-prev)*1000,err_mm=err,angle=angle,
                          shift_mm=np.linalg.norm(origin-xyz)*1000,gap_mm=h.gap_distance(t.m,t.d,t.pads)*1000,
                          proposed_mm=c.width*1000,applied_rad=cmd[5]))
        prev=tcp
        if record:
            r.update_scene(t.d,camera="front",scene_option=t.opts)
            image=r.render()[...,::-1].copy()
            cv2.putText(image,f"{method} {frame}  {err:.1f} mm  {angle:.1f} deg",(4,18),
                        cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),2)
            movie.append(image)
    if trace:
        passed=[a["err_mm"]<=5 and a["angle"]<=10 and a["step_mm"]<=1 for a in trace]
        scores.update(final_mm=err,deg=angle,frames=len(trace),sim_s=t.d.time,
                      wall_s=perf_counter()-before,length_mm=sum(p["step_mm"] for p in trace),
                      settled_s=(len(trace)-1-max([i for i,x in enumerate(passed) if not x],default=-1))/30,
                      success=int(scores["status"]=="finished" and not scores["wrong"] and len(trace)>=15 and
                                  all(passed[-15:]) and all(a["shift_mm"]<=2 and a["gap_mm"]>=30 for a in trace)))
    return scores,trace,events,movie


def main():
    t,model=Table(),policy.load()
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    rows,trace,events=[],[],[]
    video=str(h.OUT/"open_comparison.mp4")
    writer=cv2.VideoWriter(video,cv2.VideoWriter_fourcc(*"mp4v"),30,(512,192))
    assert writer.isOpened()
    count=0
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        for split,start,n in (("validation",2070000,1),("test",2080000,3)):
            for j,case in enumerate(("static","early","middle","late","turn","combined","bin","pen_turn")):
                for i in range(n):
                    movies=[]
                    for method in ("fixed","pbvs"):
                        key=dict(split=split,name="pen" if case=="pen_turn" else "block",
                                 seed=start+100*j+i,case=case,method=method)
                        s,p,e,movie=run(t,r,model,planner,key,i==0 and split=="test")
                        rows.append(s)
                        trace.extend(p)
                        events.extend(e)
                        movies.append(movie)
                    if all(movies):
                        for frame in range(max(map(len,movies))):
                            writer.write(np.hstack([m[min(frame,len(m)-1)] for m in movies]))
                            count+=1
                print(split,case,len(rows),flush=True)
    writer.release()
    cap=cv2.VideoCapture(video)
    valid=0
    while cap.read()[0]:
        valid+=1
    cap.release()
    assert valid==count and valid>0
    h.write("integrated.csv",rows)
    h.write("integrated_trace.csv",trace)
    h.write("updates.csv",events)
    (h.OUT/"integration.json").write_text(json.dumps(dict(video_frames=valid,sim_hz=30,vision_hz=5,
        video_sha=h.digest(h.OUT/"open_comparison.mp4"),max_corrections=2,disturbances=EVENT),indent=2))


if __name__=="__main__":
    main()
