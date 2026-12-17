"""Fresh fixtures after v11 losses. Independent empty rig and colour-checked front registration."""
from copy import copy
import json
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import phase09_integration as fixture
from phase09_integration import Table, advance, policy, paths, trial, h, scene, servo, fb, geo, route
from phase09_watch import sample, patch, verify_front, signature


class Rig(Table):
    def references(self,r,q):
        # A calibrated scene which never receives any task layout, even for static bodies.
        other=self.background
        other.m.cam_pos[other.top]=self.m.cam_pos[self.top]
        return other.references(self.blank_renderer,q)


def front_color(t,r,data,refs,p):
    depth,cam=data["front"]
    y,x=np.nonzero(refs["front"]-depth>.002)
    xyz=cam.origin+cam.rays(np.c_[x,y])*depth[y,x,None]
    r.update_scene(t.d,camera="front",scene_option=t.opts)
    rgb=r.render()
    near=(np.linalg.norm(xyz[:,:2]-p[:2],axis=1)<.024)&(abs(xyz[:,2]-p[2])<.003)
    if near.sum()<10:
        return None,True
    conflict=np.any((np.linalg.norm(xyz[:,:2]-p[:2],axis=1)<.065)&(xyz[:,2]>p[2]+.006))
    return np.median(rgb[y[near],x[near]],0),conflict


def frontal(t,r,anchor,original,packet,frame):
    data,refs=packet
    current=patch(data,refs,anchor)
    estimate=verify_front(anchor,original,current,frame/30)
    if estimate is None:
        return None,"shape"
    estimate.color,conflict=front_color(t,r,data,refs,estimate.item.top)
    if estimate.color is None or anchor.front_rgb is None:
        return None,"few"
    baseline=copy(anchor)
    baseline.color=anchor.front_rgb
    if np.linalg.norm(signature(baseline)-signature(estimate))>.18:
        return None,"appearance"
    if conflict:
        return None,"obstacle"
    estimate.color=anchor.color
    return estimate,"front"


def prepare(t,r,model,seed,case):
    rng=np.random.default_rng(seed)
    xy=np.array([.177,.15])+rng.uniform(-.005,.005,2)
    t.configure(seed,False)
    layout=[scene.prop("block",xy,0)]
    if case=="bin":
        layout.append(scene.prop("round_bin",[.145,-.18],1))
    t.place(layout)
    obs,objects,status=servo.initial(t,r,model,seed,"block")
    if case=="bin" and not any(o.role=="destination" for o in objects):
        return None,objects,None,"destination"
    data,refs=t.snapshot(r,seed,0)
    if obs:
        obs.front_rgb,_=front_color(t,r,data,refs,obs.item.top)
    return obs,objects,patch(data,refs,obs) if obs else None,status


def probe(t,r,model):
    rows=[]
    for k,case in enumerate(("static","middle","turn","combined","bin","replace","absent")):
        for j in range(3):
            seed=2090000+100*k+j
            obs,objects,src,status=prepare(t,r,model,seed,case)
            if obs:
                if case in fixture.EVENT:
                    fixture.perturb(t,"block",case)
                if case=="replace":
                    q=t.d.joint("block_free").qpos
                    t.d.joint("second_block_free").qpos[:]=q
                    t.surface("second_block",scene.PALETTE[1],"gloss")
                if case in ("absent","replace"):
                    t.d.joint("block_free").qpos[:3]=[-3,-3,-3]
                    t.mj.mj_forward(t.m,t.d)
                result,status=frontal(t,r,obs,src,t.snapshot(r,seed,6),6)
            else:
                result=None
            rows.append(dict(seed=seed,case=case,confirmed=int(result is not None),status=status,
                        wrong=int(result is not None and case in ("absent","replace"))))
    h.write("front_same_view.csv",rows)
    return not any(r["wrong"] for r in rows) and any(r["confirmed"] for r in rows if r["case"]=="static")


def evaluate(t,r,model,planner,key,record):
    seed,case=key["seed"],key["case"]
    begin=perf_counter()
    anchor,objects,src,why=prepare(t,r,model,seed,case)
    row=dict(**key,status=why,started=0,success=0,wrong=0,collision=0,confirmed=0,changes=0)
    trace,events,images=[],[],[]
    if anchor is None:
        return row,trace,events,images
    u,c,why=route(planner,fb.Robot.read(t),objects,geo.proposals(anchor))
    if u is None:
        row.update(status=why)
        return row,trace,events,images
    origin=t.d.body("block").xpos.copy()
    prior=t.tcp()
    row.update(started=1,status="limit",wrong=int(np.linalg.norm(anchor.item.position[:2]-origin[:2])>.01))
    last=anchor
    braking=False
    for f in range(140):
        if not len(u):
            row["status"]="stopped" if braking else "finished"
            break
        if f==fixture.EVENT.get(case):
            fixture.perturb(t,"block",case)
            origin=t.d.body("block").xpos.copy()
        if key["method"]=="fusion" and not braking and f and f%6==0:
            tick=perf_counter()
            now,orph,data,refs,ms=sample(t,r,model,seed,f)
            rest=[o for o in objects if o.object_id!=anchor.item.object_id]
            scene_ok=all(any(x.item.class_id==o.class_id and np.linalg.norm(x.item.position-o.position)<.01
                             for x in now) for o in rest)
            cloud=policy.cloud((None,data["top"][0],None,refs["top"],data["top"][1]))
            outside=np.ones(len(cloud),bool)
            for o in objects:
                outside &= np.linalg.norm(cloud[:,:2]-o.position[:2],axis=1)>.5*np.linalg.norm(o.dimensions[:2])+.024
            seen,source=None,"foreign"
            if scene_ok and not outside.any():
                near=[x for x in now if np.linalg.norm(x.item.position[:2]-last.item.position[:2])<.04]
                if servo.watch.match([last],near,orph)=="ok":
                    seen,source=near[0],"top"
                else:
                    seen,source=frontal(t,r,anchor,src,(data,refs),f)
            action="lost"
            if seen is not None:
                row["confirmed"]+=1
                current=[seen.item,*rest]
                state=fb.Robot.read(t)
                candidate,target,action=servo.revise(planner,state,c,seen,current)
                if action=="keep":
                    if fb.safe(planner,state,u,current)!="clear":
                        action="unsafe"
                elif candidate is not None:
                    if (servo.watch.ready(f,f,perf_counter()-tick,state,fb.Robot.read(t),1,1)!="ok"
                            or row["changes"]>=2):
                        action="timeout"
                    else:
                        u,c=candidate,target
                        row["changes"]+=1
                        action="replan"
                if action in ("keep","replan"):
                    last,objects=seen,current
            events.append(dict(**key,frame=f,source=source,action=action,ms=1000*(perf_counter()-tick),
                x=last.item.position[0],y=last.item.position[1],yaw=c.yaw,roll=c.q[4],width_mm=c.width*1000))
            if action not in ("keep","replan"):
                braking=True
                u=servo.brake(planner,t,objects)
                if u is None:
                    row["status"]="freeze"
                    break
        command,u=u[0],u[1:]
        step=advance(t,command)
        if step!="ok":
            row.update(status=step,collision=int(step=="collision"))
            break
        # Evaluation only. Symmetric cube contacts, 50 mm above the actual top.
        tcp,yaw=geo.pad_pose(t.d,t.pads)
        obj=t.d.body("block")
        true_angle=Rotation.from_matrix(obj.xmat.reshape(3,3)).as_euler("zyx")[0]
        err=1000*np.linalg.norm(tcp-obj.xpos-[0.,0.,.064])
        angle=abs(np.rad2deg(geo.wrap(yaw-true_angle,np.pi/2)))
        orient=np.rad2deg(np.arccos(np.clip(-geo_dir(t)@np.array([0.,0.,1.]),-1,1)))
        trace.append(dict(**key,frame=f,x=tcp[0],y=tcp[1],z=tcp[2],yaw=yaw,actual_yaw=true_angle,
            target_x=obj.xpos[0],target_y=obj.xpos[1],estimate_x=last.item.position[0],
            estimate_y=last.item.position[1],step_mm=1000*np.linalg.norm(tcp-prior),
            gap_mm=h.gap_distance(t.m,t.d,t.pads)*1000,shift_mm=1000*np.linalg.norm(origin-obj.xpos),
            wrist_error_deg=np.rad2deg(abs(c.q[4]-t.d.qpos[t.qa[4]])),tilt_deg=orient,err_mm=err,
            angle=angle,cmd_jaw=command[5]))
        prior=tcp
        if record:
            r.update_scene(t.d,camera="front",scene_option=t.opts)
            img=r.render()[...,::-1].copy()
            cv2.putText(img,f"{case} / {key['method']}",(3,14),cv2.FONT_HERSHEY_SIMPLEX,.43,(15,15,15),1)
            cv2.putText(img,f"{f/30:.2f}s  {err:.1f}mm  {angle:.1f}deg",(3,31),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            images.append(img)
    if trace:
        ok=[x["step_mm"]<=1 and x["err_mm"]<=5 and x["angle"]<=10 for x in trace]
        row.update(final_mm=err,deg=angle,frames=len(trace),wall_s=perf_counter()-begin,
                   settle_frame=1+max((i for i,x in enumerate(ok) if not x),default=-1),
                   success=int(row["status"]=="finished" and not row["wrong"] and len(ok)>=15 and all(ok[-15:])
                        and all(x["gap_mm"]>=30 and x["shift_mm"]<=2 for x in trace)))
    return row,trace,events,images


def geo_dir(t):
    return -t.d.body("gripper").xmat.reshape(3,3)[:,2]


class ParkedRig(Rig):
    """Keep uninstantiated free bodies beyond the viewing frustum before placing the scene."""
    def clear(self,q):
        super().clear(q)
        for name in scene.ALL:
            if name not in scene.cat.DESTS:
                self.d.joint(name+"_free").qpos[0]=-60.


def main(parked=False):
    t,model=(ParkedRig if parked else Rig)(),policy.load()
    prefix="parked" if parked else "fusion"
    t.background=Table()
    t.background.configure(1,False)
    t.background.place([])
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    rows,trace,events=[],[],[]
    with t.mj.Renderer(t.m,height=192,width=256) as r, t.mj.Renderer(
            t.background.m,height=192,width=256) as empty:
        t.blank_renderer=empty
        if not probe(t,r,model):
            print("Validation gate failed")
            return
        path=h.OUT/(prefix+".mp4")
        video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(512,192))
        count=0
        for j,case in enumerate(("static","early","middle","late","turn","combined","bin")):
            for i in range(6 if parked else 3):
                movies=[]
                for method in ("fixed","fusion"):
                    row,series,updates,images=evaluate(t,r,model,planner,
                         dict(seed=2100000+100*j+i,case=case,method=method),i==(3 if parked else 0))
                    rows.append(row)
                    trace.extend(series)
                    events.extend(updates)
                    movies.append(images)
                if all(movies):
                    for k in range(max(map(len,movies))):
                        video.write(np.hstack([m[min(k,len(m)-1)] for m in movies]))
                        count+=1
            print(case,len(rows),flush=True)
        video.release()
    h.write(prefix+".csv",rows)
    h.write(prefix+"_trace.csv",trace)
    h.write(prefix+"_events.csv",events)
    cap=cv2.VideoCapture(str(path))
    decoded=0
    while cap.read()[0]:
        decoded+=1
    cap.release()
    assert count==decoded and count>0
    (h.OUT/(prefix+".json")).write_text(json.dumps(dict(frames=count,sha=h.digest(path),rate=5,ctrl=30)))


if __name__=="__main__":
    main()
