"""Separate identity and deadline tests. Safe hold only, never apply an unverified worker result."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from time import perf_counter, sleep

import numpy as np
from phase09_reobserve import Table, h, scene, policy, paths, trial
import phase09_prepose as geo
import phase09_routes as routes
from phase09_routes import fb
import phase09_watch as watch


def tracking(t,r,model):
    rows=[]
    cases=("move","rotate","pair","cross","return","replace","shade","obstacle","destination")
    for split,start,n in (("validation",2000000,1),("test",2010000,3)):
        for j,case in enumerate(cases):
            for i in range(n):
                seed=start+100*j+i
                rng=np.random.default_rng(seed)
                origin=np.array([.18,.147])+rng.uniform(-.005,.005,2)
                layout=[scene.prop("block",origin,0)]
                if case in ("pair","cross"):
                    layout.append(scene.prop("second_block",origin+[.07,.055],1))
                if case=="destination":
                    layout.append(scene.prop("round_bin",[.16,-.18],4))
                t.configure(seed,False)
                t.place(layout)
                last,orphan,data0,ref0,_=watch.sample(t,r,model,seed,0)
                if not last:
                    rows.append(dict(split=split,seed=seed,case=case,status="init_failed"))
                    continue
                # Task selector: the redder of two cube observations.
                cubes=[a for a in last if a.item.class_name=="block"]
                if not cubes:
                    rows.append(dict(split=split,seed=seed,case=case,status="init_failed"))
                    continue
                target=max(cubes,key=lambda a:a.color[0]-a.color[2]).item.object_id
                anchor=next(a for a in last if a.item.object_id==target)
                patch=watch.patch(data0,ref0,anchor)
                lost=False
                for frame in range(3,49,3):
                    # Fixture only. Scene intervention never reaches the assignment function.
                    s=frame/48
                    body=t.d.joint("block_free").qpos
                    if case=="move":
                        body[:2]=origin+[0,.036*s]
                    if case=="rotate":
                        angle=.65*s
                        body[3:]=[np.cos(angle/2),0,0,np.sin(angle/2)]
                    if case=="cross":
                        body[:2]=origin+[.07*s,0]
                        t.d.joint("second_block_free").qpos[:2]=origin+[.07*(1-s),.055]
                    if case=="return":
                        body[:2]=[-3,-3] if 18<=frame<=27 else origin
                    if case=="replace" and frame==21:
                        t.d.joint("second_block_free").qpos[:]=body
                        body[:2]=[-3,-3]
                        t.surface("second_block",scene.PALETTE[1],"gloss")
                    if case=="shade":
                        t.m.geom("shade").pos[:]=[*origin,.18] if 18<=frame<=27 else [-3,0,1]
                    if case=="obstacle" and frame==21:
                        t.d.joint("bottle_free").qpos[:3]=[.234,.078,.038]
                    if case=="destination" and frame==21:
                        t.m.body("round_bin").pos[0]+=.04
                    t.mj.mj_forward(t.m,t.d)
                    now,orphan,data,refs,ms=watch.sample(t,r,model,seed,frame)
                    front=watch.verify_front(anchor,patch,watch.patch(data,refs,anchor),frame/30)
                    status=watch.match(last,now,orphan,lost)
                    found=next((a for a in now if a.item.object_id==target),None) if status=="ok" else None
                    visible=bool(t.label(r,"block").any())
                    correct=bool(found and (found.item.mask&t.label(r,"block")).sum()>.5*found.item.mask.sum())
                    err=ang=None
                    if correct:
                        err=1000*np.linalg.norm(found.item.position[:2]-body[:2])
                        ang=abs(np.rad2deg(geo.wrap(geo.axes(found.xyz[:,:2])[1]-
                                (angle if case=="rotate" else 0),np.pi/2)))
                    rows.append(dict(split=split,case=case,seed=seed,frame=frame,status=status,
                        front=int(front is not None),front_mm=1000*np.linalg.norm(front.item.position[:2]-body[:2])
                        if front and visible else None,
                        visible=int(visible),linked=int(found is not None),correct=int(correct),xy_mm=err,
                        angle_deg=ang,ms=ms,recovered=int(lost and correct)))
                    if status=="ok":
                        last=now
                    lost=status!="ok"
    h.write("identity.csv",rows)


def schedule(t,r,model,planner):
    # A single bounded slot for each worker. A worker owns the GL context on its thread.
    timings=[]
    for hz in (5,10):
        seed=2020000+hz
        t.configure(seed,False)
        t.place([scene.prop("block",[.18,.147])])
        snapshot=copy.copy(t)
        def start():
            return t.mj.Renderer(t.m,height=192,width=256)
        def sense(worker,state,empty,frame):
            snapshot.d,snapshot.blank=state,empty
            return watch.sample(snapshot,worker,model,seed,frame)
        def planning(state,obs,frame):
            if frame>=30:
                sleep(.55)
            return routes.route(planner,state,[o.item for o in obs],geo.proposals(obs[0]))
        with ThreadPoolExecutor(1) as camera, ThreadPoolExecutor(1) as plans:
            worker=camera.submit(start).result()
            sensing=work=None
            previous=-1
            revision=0
            begin=perf_counter()
            for frame in range(90):
                expected=begin+frame/30
                sleep(max(0.,expected-perf_counter()))
                enter=perf_counter()
                row=dict(hz=hz,frame=frame,wall_ms=(enter-begin)*1000,jitter_ms=(enter-expected)*1000,
                         dropped=0,busy=0)
                if sensing and sensing.done():
                    obs,orphan,_,_,_=sensing.result()
                    sensing=None
                    elapsed=perf_counter()-capture
                    row.update(age_ms=elapsed*1000,fresh=watch.timely(stamp,previous,frame,elapsed))
                    if row["fresh"]=="ok" and len(obs)==1 and obs[0].item.class_name=="block" and not orphan:
                        previous=stamp
                        if not work:
                            state=fb.Robot.read(t)
                            request=perf_counter()
                            sent,rev=stamp,revision
                            work=plans.submit(planning,state,obs,frame)
                        else:
                            row["busy"]=1
                    else:
                        revision+=1
                if work and work.done():
                    u,c,status=work.result()
                    elapsed=perf_counter()-request
                    row.update(plan_ms=elapsed*1000,guard=watch.ready(sent,frame,elapsed,state,
                               fb.Robot.read(t),revision,rev) if u is not None else status)
                    work=None
                if frame%(30//hz)==0:
                    if sensing:
                        row["dropped"]=1
                    else:
                        stamp,capture=frame,perf_counter()
                        sensing=camera.submit(sense,worker,copy.copy(t.d),copy.copy(t.blank),frame)
                t.d.ctrl[t.ua]=h.HOME
                t.mj.mj_step(t.m,t.d,nstep=h.obj.SUBSTEPS)
                t.mj.mj_forward(t.m,t.d)
                row["miss"]=int(perf_counter()>expected+1/30)
                timings.append(row)
            camera.submit(worker.close).result()
    h.write("schedule.csv",timings)


def main():
    model,t=policy.load(),Table()
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        tracking(t,r,model)
        schedule(t,r,model,planner)
    states=[watch.timely(*args) for args in [(1,1,2,.02),(0,1,2,.01),(4,1,3,.01),(2,1,9,.01),(2,1,3,.3)]]
    assert states==["order"]*3+["stale"]*2
    (h.OUT/"watchdog.json").write_text(json.dumps(dict(rejection=states,sim_hz=30,queue=1,delay_ms=550)))


if __name__=="__main__":
    main()
