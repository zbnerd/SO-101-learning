"""Phase 9h. Bounded observation window, guarded PBVS and independent test fixtures on Kaggle CPU."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
from time import perf_counter, sleep

import joblib
import numpy as np
import phase09_track as track
from phase09_track import fb, h, paths, policy, trial, Table

RATE = 30
N = 90
TICK = 1 / RATE
MODES = ("A","B","C","D")
CASES = ("static","bias5","bias10","shift","noise","partial","hidden","pair","return")


def xyz(prefix, p):
    return {prefix+key:float(v) for key, v in zip("xyz",p,strict=True)}


class Environment:
    """Only the environment changes the target. Oracle labels never select a movement."""
    def __init__(self, t, renderer, case, seed, bbox):
        self.t, self.case, self.seed = t, case, seed
        self.names = ["block"]
        if case=="pair":
            self.names.append("second_block")
            self.names.sort(key=lambda n:np.nonzero(t.label(renderer,n))[1].min())
            if seed%2:
                self.names.reverse()
        self.start = self.positions()
        self.origin = self.start.copy()
        # Simulate an opaque surface in the top depth image. No occluder flags reach the controller.
        self.patch = None
        if case in ("partial","hidden"):
            x,y,right,bottom = bbox
            self.patch = (slice(y-4,bottom+4),
                          slice(x-4, (x+right)//2 if case=="partial" else right+4))

    def positions(self):
        return np.array([self.t.d.body(n).xpos for n in self.names])

    def event(self, frame):
        t = self.t
        if self.case=="shift" and frame==8:
            track.disturb(t)
            self.origin[0,0] += .012
        if self.case=="return" and frame in (8,17):
            joint = t.d.joint("block_free")
            if frame==8:
                self.park = joint.qpos.copy()
                joint.qpos[:3] = [-4.,-2.,-5.]
            else:
                joint.qpos[:] = self.park
            joint.qvel[:] = 0.
            t.mj.mj_forward(t.m,t.d)

    def absent(self, frame):
        return self.case=="return" and 8<=frame<17


def sensor_packet(t, renderer, frame, seed, sigma, patch):
    packet = t.snapshot(renderer,seed,frame,sigma)
    if patch is not None:
        depth = packet[0]["top"][0]
        depth[patch] = np.minimum(depth[patch],.68)
    return packet


class Camera:
    """Allocate the second GL context on its owner thread. Never share a live MjData."""
    def __init__(self, t):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.worker = copy.copy(t)
        self.worker.capture_ms = []
        self.pool.submit(self.open).result()

    def open(self):
        self.renderer = self.worker.mj.Renderer(self.worker.m,height=192,width=256)

    def close(self):
        self.pool.submit(self.renderer.close).result()
        self.pool.shutdown()

    def read(self, state, blank, params):
        self.worker.d = state
        self.worker.blank = blank
        return measure(self.worker, self.renderer, *params)

    def submit(self, t, *params):
        return self.pool.submit(self.read,copy.copy(t.d),copy.copy(t.blank),params)


def measure(t, renderer, anchor, model, stamp, frame, seed, sigma, patch):
    data = sensor_packet(t,renderer,frame,seed,sigma,patch)
    items, reason = anchor.estimate(data,model)
    return items, reason, stamp, frame, (perf_counter()-stamp)*1000


def brake(planner,state,items,left):
    hold = np.tile(state.q,(left,1))
    return hold if fb.safe(planner,state,hold,items)=="clear" else None


def update(planner,state,items,estimate,remaining,stamp):
    plan, why = fb.correction(planner,state,estimate,remaining)
    if plan is not None:
        why = fb.safe(planner,state,plan,items)
    if (perf_counter()-stamp)>.5:
        return None, "expired_plan"
    return (plan if why=="clear" else None), why


def bundle(case, seed, mode, rate):
    return dict(case=case,seed=int(seed),mode=mode,hz=rate if mode in "CD" else 0)


def run(t, renderer, camera, model, planner, config, case, seed, mode, hz, video=False):
    overall = perf_counter()
    key = bundle(case, seed, mode, hz)
    base = dict(**key, started=0, success=0, wrong=0, collision=0, stops=0, corrections=0)
    target, items, why = track.initial(t,renderer,model,seed,case=="pair")
    if target is None:
        return dict(base,status=why), [], [], []
    requested = target.object_id
    aim = target.position.copy()
    if case in ("bias5","bias10"):
        aim[1] += (.005 if case=="bias5" else .010)*(-1 if seed%2 else 1)
    offset = copy.copy(target)
    offset.position = aim.copy()
    u, why, _ = planner.plan(offset,"knn","center")
    if u is not None:
        why = paths.preview(planner.empty, u,items)["status"]
    if why!="clear":
        return dict(base,status=why), [], [], []
    base.update(started=1,status="running")
    anchor = track.Anchor(items,*t.snapshot(renderer,seed,0))
    env = Environment(t,renderer,case,seed,target.bbox)
    root = t.m.body("base").id
    body = t.m.body_rootid[t.m.geom_bodyid]
    base["initial_xyz_mm"] = 1000*np.linalg.norm(aim-env.start[0])
    base["wrong"] = int(np.linalg.norm(target.position[:2]-env.start[0,:2])>.010 or
                        np.argmin(np.linalg.norm(env.start-target.position,axis=1))!=0)
    steps, watches, film = [], [], []
    truth = {0:env.start.copy()}
    previous = t.tcp()
    pending, last, held, resume_hits = None, 0, False, 0
    last_est = target.position.copy()
    base.update(skipped=0, delivered=0, ticks_late=0, overrun=0, missed_slots=0,
                initial_ms=1000*(perf_counter()-overall))
    sigma = .0004 if case=="noise" else .00015
    start = deadline = perf_counter()
    for f in range(N):
        if mode=="D":
            sleep(max(0.,deadline-perf_counter()))
        tick = perf_counter()
        # 4 holds at the intermediate posture in B. The other arms retain the original timing.
        if mode=="B" and f==8:
            stop = brake(planner,fb.Robot.read(t),items,N-f)
            if stop is None:
                base.update(status="brake_veto",stops=1)
                break
            u[f:] = stop
        result = None
        if pending and (pending.done() or f>=config["end"]+6 and not held or f>=29):
            result = pending.result()
            pending = None
        due = ((mode=="B" and f==12) or
               (mode in "CD" and 6<=f<=config["end"] and f%(RATE//hz)==0))
        if held:
            due = f<=config["end"] and f%3==0 and f>last
        if due:
            if pending or result:
                base["skipped"] += 1
            else:
                params = (anchor,model,perf_counter(),f,seed,sigma,env.patch if f>=8 else None)
                if mode=="D":
                    pending = camera.submit(t,*params)
                else:
                    result = measure(t,renderer,*params)
        if result is not None:
            fresh, reason, stamp, frame, cost = result
            age = 1000*(perf_counter()-stamp)
            validity = fb.freshness(frame,last,f,age)
            last = max(frame,last)
            pick = next((o for o in fresh if o.object_id==requested),None)
            ok = validity=="fresh" and pick is not None
            record = dict(**key, frame=frame, received=f, capture_sim_s=frame*TICK,
                          capture_wall_ms=1000*(stamp-start), inference_ms=cost, receive_ms=age,
                          reason=reason if validity=="fresh" else validity, accepted=int(ok),
                          track_id=requested, retained=0, wrong=0, corrected=0)
            if ok:
                # Score separately at capture time. Never feed ground truth into update().
                positions = truth[frame]
                selected = np.linalg.norm(positions-pick.position,axis=1)
                error = selected[0]*1000
                wrong = int(env.absent(frame) or selected.argmin()!=0 or error>10)
                record.update(retained=1-wrong, wrong=wrong, error_mm=error, **xyz("meas_",pick.position))
                base["wrong"] |= wrong
                last_est = pick.position.copy()
                items = fresh
                resume_hits += 1
                change = np.linalg.norm(aim-last_est)*1000
                record["innovation_mm"] = change
                if (not held or resume_hits>=2) and (held or mode=="B" or change>=config["deadband"]):
                    plan, status = update(planner,fb.Robot.read(t),items,last_est,N-f,stamp)
                    record["plan_status"] = status
                    if plan is None:
                        ok = False
                        record["reason"] = status
                    else:
                        u[f:] = plan
                        aim = last_est.copy()
                        held = False
                        base["corrections"] += 1
                        record.update(corrected=1,apply_ms=1000*(perf_counter()-stamp),apply_sim_ms=(f-frame)*1000/RATE)
            if not ok:
                resume_hits = 0
                if not held:
                    held = True
                    base["stops"] += 1
                    stop = brake(planner,fb.Robot.read(t),items,N-f)
                    if stop is None:
                        watches.append(record)
                        base["status"] = "brake_veto"
                        break
                    u[f:] = stop
            watches.append(record)
        command = perf_counter()
        t.d.ctrl[t.ua] = u[f]
        for _ in range(h.obj.SUBSTEPS):
            t.mj.mj_step(t.m,t.d)
            if t.d.ncon and np.any(body[t.d.contact.geom]==root):
                base["collision"] = 1
                break
        t.mj.mj_forward(t.m,t.d)
        env.event(f+1)
        if t.d.ncon and np.any(body[t.d.contact.geom]==root):
            base["collision"] = 1
        actual = env.positions()
        truth[f+1] = actual
        absent = env.absent(f+1)
        tcp = t.tcp()
        err = (tcp-env.origin[0]-[0,0,.05])*1000
        distance = np.linalg.norm(tcp-previous)*1000
        previous = tcp
        row = dict(**key,frame=f+1,t_s=t.d.time,held=int(held),absent=int(absent),
                   xy_mm=np.linalg.norm(err[:2]),dz_mm=abs(err[2]),step_mm=distance,
                   gap_mm=h.gap_distance(t.m,t.d,t.pads)*1000,
                   shift_mm=0. if absent else np.max(np.linalg.norm(actual-env.origin,axis=1))*1000,
                   estimate_mm=1000*np.linalg.norm(aim-env.origin[0]),
                   **xyz("tcp_",tcp),**xyz("est_",last_est),**xyz("aim_",aim),
                   **xyz("goal_",env.origin[0]+[0,0,.05]),**xyz("actual_",actual[0]))
        row.update({f"{k}{i}":v for k,vec in (("q",t.d.qpos[t.qa]),("u",u[f])) for i,v in enumerate(vec)})
        if video:
            film.append(t.d.qpos.copy())
        done = perf_counter()
        row.update(command_ms=1000*(command-tick),loop_ms=1000*(done-tick),
                   apply_wall_ms=1000*(command-start),slip_ms=1000*(tick-deadline) if mode=="D" else None)
        steps.append(row)
        base["delivered"] += 1
        base["overrun"] += int(done-tick>TICK)
        if mode=="D":
            base["ticks_late"] += int(tick-deadline>TICK)
            deadline += TICK
            if done>deadline:
                missed = int((done-deadline)//TICK)+1
                base["missed_slots"] += missed
                deadline += missed*TICK
        if base["collision"] or t.d.warning.number.any():
            base["status"] = "contact_or_warning"
            break
    if pending:
        pending.result()
    base.update(wall_s=perf_counter()-start,task_ms=1000*(perf_counter()-overall))
    return finish(base,steps,watches,held), steps, watches, film


def finish(row, steps, events, held):
    if not steps:
        return row
    stop = steps[-15:]
    tail = steps[-1]
    committed = [r for r in events if r["corrected"]]
    row.update(samples=len(events), accepted=sum(r["accepted"] for r in events),
               retained=sum(r["retained"] for r in events), path_mm=sum(r["step_mm"] for r in steps),
               final_xy_mm=tail["xy_mm"], final_z_mm=tail["dz_mm"], sim_s=tail["t_s"],
               final_xyz_mm=np.hypot(tail["xy_mm"],tail["dz_mm"]),
               pre_mm=steps[min(7,len(steps)-1)]["estimate_mm"], post_mm=tail["estimate_mm"],
               min_gap_mm=min(r["gap_mm"] for r in steps), max_shift_mm=max(r["shift_mm"] for r in steps),
               track_loss=sum(1-r["accepted"] for r in events), apply_count=len(committed))
    for axis in "xyz":
        row["before_"+axis] = 1000*(steps[min(7,len(steps)-1)]["aim_"+axis]
                                    -steps[min(7,len(steps)-1)]["goal_"+axis])+(50 if axis=="z" else 0)
        row["after_"+axis] = 1000*(tail["aim_"+axis]-tail["goal_"+axis])+(50 if axis=="z" else 0)
        row["tcp_"+axis] = 1000*(tail["tcp_"+axis]-tail["goal_"+axis])
    settled = [r["t_s"] for r in steps if np.hypot(r["xy_mm"],r["dz_mm"])>5]
    if len(steps)==N and (not settled or settled[-1]<steps[-15]["t_s"]):
        row["settle_s"] = (settled[-1] if settled else 0)+TICK
    if row["status"]=="running":
        row["status"] = ("held" if held else "wrong" if row["wrong"] else
                         "shift" if row["max_shift_mm"]>2 else
                         "gripper" if row["min_gap_mm"]<30 else
                         "residual" if any(r["xy_mm"]>20 or r["dz_mm"]>15 or r["step_mm"]>1 for r in stop)
                         else "ok")
    row["success"] = int(len(steps)==N and row["status"]=="ok" and not row["collision"])
    row["tight"] = int(row["success"] and "settle_s" in row)
    return row


def snapshot_movie(t, renderer, film):
    # Render only after the timed trial, in a copy. Joint traces are the commands' measured response.
    state = copy.copy(t.d)
    frames = []
    for qpos in film:
        state.qpos[:] = qpos
        t.mj.mj_forward(t.m,state)
        views = []
        for view in ("front","top"):
            renderer.update_scene(state,camera=view,scene_option=t.opts)
            views.append(renderer.render().copy())
        frames.append(np.vstack(views))
    return frames


def movie(clips):
    import cv2
    if "A" not in clips or "C" not in clips or min(map(len,clips.values()))<N:
        return False
    output = cv2.VideoWriter(str(h.OUT/"servo_compare.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30,(1024,768))
    if not output.isOpened():
        return False
    try:
        for i in range(N):
            frame = np.hstack([clips[k][i] for k in "AC"])
            frame = cv2.resize(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),(1024,768))
            for x,key in [(10,"A / Fixed"),(522,"C / Periodic")]:
                cv2.putText(frame,f"{key}   {(i+1)/30:.2f} s",(x,32),cv2.FONT_HERSHEY_SIMPLEX,.72,(0,0,0),2)
            output.write(frame)
    finally:
        output.release()
    source = cv2.VideoCapture(str(h.OUT/"servo_compare.mp4"))
    count = sum(source.read()[0] for _ in range(N))
    source.release()
    return count==N


def rank(rows,hz):
    # Validation only. Count inability to start and every hold in the denominator.
    r = [a for a in rows if a["hz"]==hz]
    return (-(sum(a["wrong"]+a["collision"] for a in r)),sum(a.get("tight",0) for a in r),
            sum(a["success"] for a in r),-sum(a.get("missed_slots",0) for a in r),-hz)


def save(prefix, rows, events, trace):
    for suffix, records in (("",rows),("_events",events),("_steps",trace)):
        if records:
            h.write(prefix+suffix+".csv",records)


def compare(t,renderer,camera,model,planner,config):
    rows, events, trace = [], [], []
    # C and D at both rates on matched, distinct validation scenes.
    for i,case in enumerate(("static","bias5","shift")):
        for j in range(2):
            for hz in (5,10):
                for mode in "CD":
                    row,steps,seen,_ = run(t,renderer,camera,model,planner,config,case,1120000+100*i+j,mode,hz)
                    rows.append(row)
                    events.extend(seen)
                    trace.extend(steps)
        save("servo_val",rows,events,trace)
        print("validation",case,[rank(rows,k) for k in (5,10)],flush=True)
    hz = max((5,10),key=lambda k:rank(rows,k))
    if rank(rows,hz)[0] or not rank(rows,hz)[2]:
        return {"qualified":False}
    config.update(hz=hz,qualified=True)
    (h.OUT/"servo_lock.json").write_text(json.dumps(config,indent=2)+"\n")
    rows, events, trace = [], [], []
    clips = {}
    video_seed = None
    for i,case in enumerate(CASES):
        for j in range(20 if i==0 else 6):
            seed = 1130000+100*i+j
            for mode in MODES:
                capture = case=="bias10" and mode in "AC" and video_seed in (None,seed)
                row,steps,seen,film = run(t,renderer,camera,model,planner,config,case,seed,mode,hz,capture)
                if capture and len(film)==N:
                    if video_seed is None:
                        video_seed = seed
                    clips[mode] = snapshot_movie(t,renderer,film)
                rows.append(row)
                trace.extend(steps)
                events.extend(seen)
        save("servo",rows,events,trace)
        group = [r for r in rows if r["case"]==case]
        print(case,[(m,sum(r["success"] for r in group if r["mode"]==m)) for m in MODES],flush=True)
        if any(r["wrong"] or r["collision"] for r in group):
            print("safety stop",case,flush=True)
            break
    # Keep only one matched set of trajectories per condition for the public figures.
    example = {case:next((r["seed"] for r in rows if r["case"]==case and r["started"]),None)
               for case in CASES}
    h.write("servo_example.csv",[r for r in trace if r["seed"]==example[r["case"]]])
    recorded = movie(clips)
    return dict(**config,video=recorded,video_seed=video_seed,attempts=len(rows),
                snapshots=len(events),samples=len(trace),examples=example)


def main():
    import sys
    assert len(sys.argv)==3
    config = dict(end=int(sys.argv[1]), deadband=2., track_csv=sys.argv[2])
    assert config["end"] in (12,18,24,30)
    t, model = Table(), policy.load()
    planner = paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags = t.m.opt.enableflags
    planner.calibrate()
    camera = Camera(t)
    try:
        with t.mj.Renderer(t.m,height=192,width=256) as renderer:
            report = compare(t,renderer,camera,model,planner,config)
    finally:
        camera.close()
    report.update(sources={Path(m.__file__).name:h.digest(Path(m.__file__)) for m in (track,fb,sys.modules[__name__])},
                  bank_s=planner.bank_s, mj=t.mj.__version__, numpy=np.__version__,
                  files={p.name:h.digest(p) for p in h.OUT.glob("servo*") if p.is_file()})
    (h.OUT/"servo.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
