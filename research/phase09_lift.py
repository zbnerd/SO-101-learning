"""Kaggle CPU, static cube only. Continue the live 9i simulation through lift and hold."""
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import phase09_contact as old
from phase09_contact import cam, h, fb, arm, Target
import phase09_lift_control as ctl
import phase09_lift_audit as audit

SPLITS = dict(validation=(2401000, 5), regression=(2311000, 16), test=(2411000, 30),
              stress=(2421000, 4))
STRESS = dict(base={}, slow=dict(seconds=3), fast=dict(seconds=1.5),
              heavy=dict(mass_scale=4), low=dict(mu=.10), slick=dict(mu=.025),
              bias=dict(error_mm=3))


def fixture(t, mass_scale=1, mu=None, **unused):
    # Apply to a fresh model before the first observation only. Planner remains nominal.
    m = t.m
    if mass_scale != 1:
        idx = m.body("block").id
        m.body_mass[idx] *= mass_scale
        m.body_inertia[idx] *= mass_scale
        t.mj.mj_setConst(m, t.d)
    if mu is not None:
        m.geom_friction[t.pads, 0] = mu


def gate(status, log, width, negative):
    history = [(x["gap_mm"], x["left"], x["right"]) for x in log if x["stage"] == "close"]
    lower = [x for x in log if x["stage"] == "lower"]
    before = lower[-1]["gap_mm"] if lower else np.nan
    if history:
        for side in (1, 2):
            # Paired channel dropout. These are sensor negatives, not additional physical trials.
            masked = np.array(history)
            masked[:, side] = 0
            negative.append(dict(kind="mute_"+str(side),
                                 decision=ctl.admission(status, masked, before, width)))
        single = 0
        allowed = 0
        for i in range(3, len(history)+1):
            sample = history[i-1]
            if min(sample[1:]) < arm.TOUCH <= max(sample[1:]):
                single += 1
                allowed += ctl.admission("finished", history[:i], before, width) == "bilateral_candidate"
        negative.append(dict(kind="unilateral_frames", count=single, grants=allowed))
    return ctl.admission(status, history, before, width)


def measure(t, origin):
    """Retain audit channels separately from the sensor channels used by the monitor."""
    f, alarm, _ = old.sensed(t, closing=True)
    stop = ctl.monitor(f, alarm, t.d.warning.number.any(), t.d.qpos[t.qa[5]]-origin[3])
    return audit.label(t, origin[:3]), stop


def execute(t, commands):
    m, d, mj = t.m, t.d, t.mj
    origin = (d.body("block").xpos[2], t.tcp(), audit.relative(d), d.qpos[t.qa[5]])
    n = len(commands)-ctl.HOLD
    frames, data = [], []
    start_time = d.time
    for i, cmd in enumerate(commands):
        d.ctrl[t.ua] = cmd
        k = len(data)
        for sub in range(h.obj.SUBSTEPS):
            # MuJoCo solves contacts at the start of each integration interval.
            mj.mj_step(m, d)
            x, stop = measure(t, origin)
            data.append(x)
            if stop:
                break
        mj.mj_forward(m, d)
        end, last = measure(t, origin)
        stop = stop or last
        block = data[k:] + [end]
        frames.append(dict(stage="lift" if i<n else "hold", frame=i, substeps=sub+1,
                           t=d.time-start_time, jaw=d.qpos[t.qa[5]], jaw_cmd=cmd[5],
                           gap_mm=1000*h.gap_distance(m, d, t.pads),
                           frame_peak=max(max(x["left_n"], x["right_n"]) for x in block),
                           lost=sum(1-x["both"] for x in data[k:]), alarm=stop,
                           **end, **dict(zip(("pan","shoulder","elbow","flex","roll"), cmd[:5]))))
        if stop:
            break
    data.append(end)
    score = audit.classify(data, n, stop, m.opt.timestep, origin[0]*1000)
    assert abs(d.time-start_time-score["steps"]*m.opt.timestep) < 1e-7
    return frames, score, stop


def trial(t, r, p, seed, pre, status, method, seconds, row, negative):
    log, empty = [], []
    start = old.truth(t)
    status = status if pre is None else old.run(t, r, p, seed, pre, method, log, row, empty)
    row["status"] = status
    old.score(row, log, start)  # Seal the 9i score before any intentional vertical motion.
    for neg in empty:
        negative.append(dict(kind="empty_fixture", decision=neg["prediction"], peak=neg["peak_n"]))
    decision = gate(status, log, row.get("width_mm", np.nan), negative)
    row.update(decision=decision, permit=0, lift=0, hold=0, pipeline=0, result=status,
               seconds=seconds, safety_stop=0, sim_end_s=t.d.time)
    if decision != "bilateral_candidate":
        if status == "finished":
            row["result"] = decision
        return []
    state = fb.Robot.read(t)
    target = Target(np.array([row["x_est"], row["y_est"]]), row["axis_est"],
                    row["width_mm"]*.001, row["width_mm"]*.001)
    u, check = ctl.vertical(p, state, target, seconds)
    if u is not None:
        row.update(zip(("cmd_v", "cmd_a", "cmd_jerk"), arm.rates(state.ctrl, u)))
    if check != "clear":
        row.update(result="plan_"+check, safety_stop=1)
        return []
    assert (u[:, 5] == state.ctrl[5]).all()
    row.update(permit=1, jaw_ctrl=state.ctrl[5], jaw_start=state.q[5], start_s=t.d.time)
    frames, score, stop = execute(t, u)
    row.update(score)
    row.update(sim_end_s=t.d.time, safety_stop=int(bool(stop)),
               pipeline=int(row["qualified"] and row["hold"]),
               collision=int(row["collision"] or score["wrong_contact"] or stop=="collision"),
               overload=int(row["overload"] or stop=="excessive_force"))
    return frames


def run(split, model):
    rows, traces, negatives = [], [], []
    start, count = SPLITS[split]
    for condition, config in (STRESS if split=="stress" else dict(base={})).items():
        t = cam.ParkedRig()
        fixture(t, **config)
        t.background = cam.Table()
        t.background.configure(1, False)
        t.background.place([])
        p = cam.paths.Planner(cam.trial.scenes.setup())
        p.m.opt.enableflags = t.m.opt.enableflags
        with t.mj.Renderer(t.m,height=192,width=256) as r, t.mj.Renderer(
                t.background.m,height=192,width=256) as blank:
            t.blank_renderer = blank
            for seed in range(start, start+count):
                for method in (("adaptive",) if split == "stress" else ("opening", "adaptive")):
                    tick = perf_counter()
                    pre, status = old.initial(t, r, model, p, seed)
                    if pre and config.get("error_mm"):
                        # Bias the initial point cloud only. Reobservation remains active.
                        obs = copy(pre[0])
                        obs.xyz = obs.xyz.copy()
                        obs.xyz[:, 0] += config["error_mm"]*.001
                        pre = (obs, *pre[1:])
                    tag = dict(seed=seed, method=method, condition=condition)
                    row = dict(**tag, started=0, down=0, mass=t.m.body("block").mass[0],
                               pad_mu=t.m.geom_friction[t.pads[0], 0])
                    neg = []
                    trace = trial(t, r, p, seed, pre, status, method, config.get("seconds", 2), row, neg)
                    row["wall_s"] = perf_counter()-tick-row.get("control_s", 0)
                    rows.append(row)
                    traces.extend(dict(**tag, **v) for v in trace)
                    negatives.extend(dict(**tag, **v) for v in neg)
                    print(split, seed, method, condition, row["result"], row.get("slip_max"), flush=True)
    for name, data in (("trials",rows), ("trace",traces), ("negatives",negatives)):
        h.write(split+"_"+name+".csv", data)
    cfg = dict(split=split, seeds=[start,count], hz=ctl.HZ, dt=t.m.opt.timestep,
               substeps=h.obj.SUBSTEPS, gravity=t.m.opt.gravity.tolist(), stress=STRESS,
               thresholds=[audit.MIN_HEIGHT, audit.MAX_SLIP, audit.MAX_TURN, arm.TOUCH, arm.FORCE_MAX],
               numpy=np.__version__, mujoco=t.mj.__version__,
               scripts={f.name:h.digest(f) for f in sorted(Path(".").glob("phase09*.py"))})
    (h.OUT/(split+".json")).write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    frozen = cam.policy.load()
    for part in sys.argv[1:]:
        run(part, frozen)
