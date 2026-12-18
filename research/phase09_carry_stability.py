"""Kaggle CPU. Independent control comparisons starting from the same loaded jaw."""
from contextlib import contextmanager
from copy import copy
import json
import numpy as np

import phase09_lift as lift
from phase09_lift import audit, cam, old, ctl, h, fb, arm, Target


@contextmanager
def rig():
    t = cam.ParkedRig()
    t.background = cam.Table()
    t.background.configure(1, False)
    t.background.place([])
    p = cam.paths.Planner(cam.trial.scenes.setup())
    p.m.opt.enableflags = t.m.opt.enableflags
    with t.mj.Renderer(t.m, height=192, width=256) as r, t.mj.Renderer(
            t.background.m, height=192, width=256) as blank:
        t.blank_renderer = blank
        yield t, r, p, cam.policy.load()


def profile(mode):
    x = np.arange(1,61)/60
    if mode == "B":
        x = x*(.55+.45*x)
        return x**3*(10-15*x+6*x*x)
    if mode == "C":
        return np.r_[.1*arm.ramp(20), .1+.9*arm.ramp(40)]
    if mode == "D":
        # Symmetric constant-jerk intervals (+, -, -, +), normalized integral = 1.
        return (32/6)*(x**3-2*np.maximum(x-.25,0)**3+2*np.maximum(x-.75,0)**3)
    return arm.ramp(60)


def plan(p, state, target, mode):
    if mode in ("A","E"):
        return ctl.vertical(p, state, target, 2)
    q = state.q.copy()
    x, yaw = arm.pose(p,q)
    tilt = np.pi/2-sum(q[1:4])
    u = []
    for amount in profile(mode):
        q = arm.solve(p,q,x+[0,0,.05*amount],yaw,state.q[5],tilt)
        if q is None:
            return None,"ik"
        u.append(np.r_[q[:5]+(state.ctrl-state.q)[:5],state.ctrl[5]])
    u = np.vstack([u,np.tile(u[-1],(60,1))])
    return u, arm.preview(p,state,u,target,True)


def ramp_lift(t, u, mode, manager=None):
    """Measure at solver instants. E ramps the arm actuators inside each 30 Hz interval."""
    d, m = t.d,t.m
    origin = (d.body("block").xpos[2],t.tcp(),audit.relative(d),d.qpos[t.qa[5]])
    samples = []
    trace = []
    steps = h.obj.SUBSTEPS
    stop = ""
    for i, cmd in enumerate(u):
        if manager and i==60:
            manager.hold(u[i:])
        prev = d.ctrl[t.ua].copy()
        for j in range(steps):
            d.ctrl[t.ua] = prev+(cmd-prev)*((j+1)/steps) if mode=="E" else cmd
            t.mj.mj_step(m,d)
            a,stop = lift.measure(t,origin)
            samples.append(a)
            if i < 12 or (j==0 and i%3==0):
                trace.append(dict(step=i*steps+j, time=(i*steps+j)*m.opt.timestep,
                                  elbow_ctrl=d.ctrl[t.ua[2]], elbow=d.qpos[t.qa[2]],
                                  **{k:a[k] for k in ("height_mm","tcp_mm","free","az","left_n",
                                                       "right_n","slip_mm","load_n","tangent_z")}))
            if stop:
                break
        t.mj.mj_forward(m,d)
        end, last = lift.measure(t,origin)
        stop = stop or last
        if stop:
            break
    peak = max(abs(x["az"]) for x in samples[:180])
    score = audit.classify(samples+[end],60,stop,m.opt.timestep,origin[0]*1000)
    return {**score, "first300ms_abs_az":peak, "abort":stop},trace


def close(t,r,p,seed,pre,status):
    row = dict(seed=seed,started=0,down=0)
    log = []
    start = old.truth(t)
    if pre is not None:
        status = old.run(t,r,p,seed,pre,"adaptive",log,row,[])
    row["status"] = status
    old.score(row,log,start)
    decision = lift.gate(status,log,row.get("width_mm",np.nan),[])
    row["decision"] = decision
    if decision != "bilateral_candidate":
        return row,None
    width = row["width_mm"]*.001
    return row,Target(np.array([row["x_est"],row["y_est"]]), row["axis_est"], width,width)


def series(split, seeds, modes):
    rows, timeline = [], []
    with rig() as (t,r,p,model):
        for seed in seeds:
            pre,status = old.initial(t,r,model,p,seed)
            before,target = close(t,r,p,seed,pre,status)
            for mode in modes:
                rec = dict(**before,mode=mode,permit=0,lift=0,hold=0,pipeline=0,result=status)
                rows.append(rec)
                if target is None:
                    rec["result"] = before["status"]
                    continue
                branch = copy(t)
                branch.d = copy(t.d)
                state = fb.Robot.read(branch)
                u,why = plan(p,state,target,mode)
                if why!="clear":
                    rec["result"] = "plan_"+why
                    continue
                score,trace = ramp_lift(branch,u,mode)
                rec.update(score,permit=1,pipeline=int(before["qualified"] and score["hold"]))
                rec.update(zip(("cmd_v","cmd_a","cmd_jerk"),arm.rates(state.ctrl,u)))
                timeline.extend(dict(seed=seed,mode=mode,**x) for x in trace)
            print(split, seed, rows[-1]["result"],flush=True)
    h.write(split+".csv",rows)
    h.write(split+"_steps.csv",timeline)


def start():
    series("regression",range(2411000,2411030),"A")
    series("ramp_validation",[2401000,2411001,2411007,*range(2501000,2501005)],"ABCDE")
    (h.OUT/"ramp.json").write_text(json.dumps(dict(rate=30,steps=h.obj.SUBSTEPS,
        methods=["quintic","slow_start","two_stage","jerk_limited","substep_ramp"],
        regression_only=[2411001,2411007],validation=[2401000,*range(2501000,2501005)]),indent=2))


def response():
    """Isolated first 0.4 s on validation fixtures. Only one parameter changes per branch."""
    rows=[]
    with rig() as (t,r,p,model):
        for seed in (2401000,2501000,2501001,2501002):
            pre,status=old.initial(t,r,model,p,seed)
            before,target=close(t,r,p,seed,pre,status)
            if target is None:
                continue
            state=fb.Robot.read(t)
            u,why=plan(p,state,target,"A")
            assert why=="clear"
            for key in ("base","half_dt","damping","soft_pad","iterations","ramp"):
                mj=t.mj
                m=copy(t.m)
                d=copy(t.d)
                steps=h.obj.SUBSTEPS
                if key=="half_dt":
                    m.opt.timestep/=2
                    steps*=2
                elif key=="damping":
                    m.actuator_biasprm[t.ua[:5],2]*=1.2
                elif key=="soft_pad":
                    m.geom_solref[t.pads,0]*=1.4
                elif key=="iterations":
                    m.opt.iterations*=2
                a=copy(t)
                a.m,a.d=m,d
                origin=(d.body("block").xpos[2],t.tcp(),audit.relative(d),state.q[5])
                rows0=[]
                stop=""
                for cmd in u[:12]:
                    prev=d.ctrl[t.ua].copy()
                    for j in range(steps):
                        d.ctrl[t.ua]=prev+(cmd-prev)*(j+1)/steps if key=="ramp" else cmd
                        mj.mj_step(m,d)
                        val,stop=lift.measure(a,origin)
                        rows0.append(val)
                        if stop:
                            break
                    mj.mj_forward(m,d)
                    if stop:
                        break
                rows.append(dict(seed=seed,setting=key,dt=m.opt.timestep,iterations=m.opt.iterations,
                    kv=-m.actuator_biasprm[t.ua[2],2],pad_time=m.geom_solref[t.pads[0],0],
                    push_mm=before["push_mm"],abort=stop,
                    returns=int(np.sum(np.diff([v["free"] for v in rows0])<0)),
                    peak_az=max(abs(v["az"]) for v in rows0),peak_joint=max(v["a_peak"] for v in rows0),
                    slip_mm=max(v["slip_mm"] for v in rows0)))
    h.write("response.csv",rows)
