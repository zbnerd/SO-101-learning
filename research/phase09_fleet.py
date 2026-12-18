"""Private CPU. Single rigid object and bin, plus guarded two-object pilots and multi-object selection."""

from zipfile import ZipFile
from phase09_fleet_place import finish, refine, footprint
from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter, sleep

import numpy as np

import phase09_catalog as cat
from phase09_fsm import parallel, rig, h
from phase09_fsm_task import Task, Stream, Stop, bins, arm, cam, lift, fb
from phase09_range_layout import scene
from phase09_fleet_protocol import jobs, rank, OBJECTS, COLORS
from phase09_fleet_sequence import WithNeighbor, rescan
from phase09_fleet_policy import candidates, goal_for, preview, audit_lift


def layout(mode, name, seed):
    if mode == "legacy":
        return scene("3b", seed, Path("pick.json")).props(cam.scene.prop)
    rng = np.random.default_rng(seed)
    props = bins.layout(seed, cat.DESTS[seed % 2])

    def obj(n, xy):
        color = COLORS.get(n.removeprefix("second_"), int(rng.integers(7)))
        return cam.scene.prop(n, xy, color, rng.uniform(-0.27, 0.27))

    target = obj(name, props[0]["xy"])
    if mode == "solo":
        return [target, props[1]]
    if mode == "multiple":
        # Fixed task slots, target order shuffled so neither label nor index predicts position.
        slots = np.array([[0.18, 0.14], [0.075, 0.225], [0.29, 0.14], [0.245, 0.275]])
        slots += rng.uniform(-0.007, 0.007, slots.shape)
        return [obj(n, xy) for n, xy in zip(rng.permutation(OBJECTS[:4]), slots)] + [props[1]]
    side = obj(
        {"absent": "brick", "mixed": "can"}.get(mode, "second_block"),
        [0.285, 0.22] + rng.uniform(-0.005, 0.005, 2),
    )
    return [side, props[1]] if mode == "absent" else [target, side, props[1]]


def acquire(a, request, mode, tracks):
    t, r, seed = a.t, a.r, a.seed
    a.go("OBSERVE")
    _, (dest, why) = bins.observe(t, r, seed, 0)
    a.rec["bin_view"] = why
    a.go("SELECT_TARGET")
    history = cam.policy.Tracker()
    track_id = None
    for frame in range(3):
        now, orphan, data, refs, _ = cam.servo.watch.sample(t, r, a.model, seed, frame)
        items = history.update([x.item for x in now])
        matches = [o for o in items if o.class_name == request]
        if mode in ("by_id", "twin") and frame == 0 and len(matches) == 2:
            track_id = min(matches, key=lambda o: o.position[0]).object_id
        for obj in items:
            tracks.append(
                dict(
                    seed=seed,
                    frame=frame,
                    track=obj.object_id,
                    label=obj.class_name,
                    x=obj.position[0],
                    y=obj.position[1],
                    z=obj.position[2],
                    top=obj.top[2],
                    confidence=obj.confidence,
                    seen=obj.streak,
                    visible=obj.status,
                    front=int(obj.confirmed),
                    pixels=int(obj.mask.sum()),
                    dim_x=obj.dimensions[0],
                    dim_y=obj.dimensions[1],
                    axis=obj.orientation,
                    sigma_mm=obj.uncertainty_mm,
                )
            )
    a.rec.update(found=len(matches), objects=len(items), orphan=orphan)
    if mode in ("by_id", "twin") and track_id is None:
        raise Stop("id_ambiguous")
    target, reason = cam.policy.choose(items, request, track_id)
    if target is None:
        raise Stop(reason)
    a.rec.update(
        track=target.object_id, x=target.position[0], y=target.position[1], z=target.position[2]
    )
    if orphan or any(o.status != "visible" or o.streak < 3 for o in items):
        raise Stop("unconfirmed_scene")
    if why != "clear" or not any(o.class_name == dest.name for o in items):
        raise Stop("bin_" + why)
    if mode == "solo" and len(items) != 2:
        raise Stop("unmapped_obstacle")
    if mode in ("multiple", "legacy") and len(items) != 5:
        raise Stop("unmapped_obstacle")
    a.first = dest
    a.history = history
    a.rec.update(rank(items, t.tcp()[:2], dest.center, target.object_id))
    a.c.target = f"{a.c.task}/object/{target.object_id}"
    a.c.destination = f"{a.c.task}/bin/{next(o.object_id for o in items if o.class_name == dest.name)}"
    a.go("ESTIMATE_POSE")
    obs = next(z for z in now if z.item is target)
    obs.front_rgb, _ = cam.front_color(t, r, data, refs, target.top)
    src = cam.patch(data, refs, obs)
    a.observed(anchor=obs, bin=dest)
    a.rec["selected"] = 1
    return obs, src, items


def control(a, request, mode, tracks, proposals, permitted):
    t, p, rec = a.t, a.p, a.rec
    obs, src, items = acquire(a, request, mode, tracks)
    a.go("PLAN_GRASP")
    options = candidates(obs, a.seed, proposals, rec)
    if not options:
        raise Stop("no_candidate")
    a.go("PLAN_APPROACH")
    u, c, why = cam.route(p, fb.Robot.read(t), items, options)
    if u is None:
        raise Stop("approach_" + why)
    rec.update(plan=1, axis=c.yaw, wrist=c.q[4], choice=c.key)
    if mode in ("mixed", "twin"):
        others = [o for o in items if o.role not in ("destination", "target")]
        if len(others) != 1 or not others[0].confirmed or others[0].class_name not in ("block", "can"):
            raise Stop("unmapped_neighbor")
        a.neighbor = others[0]
    elif mode != "solo":
        raise Stop("preview_only")
    if request not in permitted:
        raise Stop("development_gate")
    if request in ("can", "brick"):
        refine(t, a.high, obs, a.seed)
    a.go("APPROACH")
    a.authorize(u, False)
    recent = []
    for cmd in u:
        why = cam.advance(t, cmd)
        if why != "ok":
            raise Stop(why)
        tcp, yaw = cam.geo.pad_pose(t.d, t.pads)
        recent.append(
            np.linalg.norm(tcp - c.pre) < 0.005 and abs(cam.geo.wrap(yaw - c.yaw)) < np.deg2rad(10)
        )
    if len(recent) < 15 or not all(recent[-15:]):
        raise Stop("unsettled")
    rec.update(approach=1)
    if request == "glasses":
        raise Stop("bridge_safety_gate")
    goal = goal_for(obs, c)
    if goal is None:
        raise Stop("unsupported_profile")
    a.dims = footprint(obs, goal) if request != "block" else np.full(3, goal.width)
    log = []
    for stage, n in (("approach", 32), ("lower", 40), ("close", 0)):
        if stage == "lower":
            a.go("REOBSERVE")
            frame = len(u) + len(log)
            fresh, why = cam.frontal(t, a.r, obs, src, t.snapshot(a.r, a.seed, frame), frame)
            if fresh is None:
                raise Stop("view_" + why)
            new = goal_for(fresh, c)
            if new is None or np.linalg.norm(new.xy - goal.xy) > 0.005:
                raise Stop("view_mismatch")
            goal = new
        a.observed(goal=goal, encoder=t.d.qpos[t.qa])
        if stage != "approach":
            a.go("DESCEND" if stage == "lower" else "GRASP")
        z = goal.top * 0.5 + (0.054 if stage == "approach" else 0.004)
        rec.update(width_mm=goal.width * 1000, height_mm=goal.top * 1000)
        state = fb.Robot.read(t)
        angle = arm.angle_for(p, min(0.0394, goal.width + 0.009))
        cmd = (
            arm.closure(p, state.ctrl, goal, "adaptive")
            if stage == "close"
            else arm.path(p, state.ctrl, goal, z, angle, n)
        )
        why = preview(p, state, cmd, goal, request, stage == "close")
        if why != "clear":
            raise Stop(stage + "_" + why)
        a.authorize(cmd, False)
        status = lift.old.execute(t, cmd, stage, log)
        if status != "ok":
            raise Stop(stage + "_" + status)
        if stage == "lower":
            pos, axis = cam.geo.pad_pose(t.d, t.pads)
            if np.linalg.norm(pos - np.r_[goal.xy, z]) > 0.005 or abs(
                cam.geo.wrap(axis - goal.yaw)
            ) > np.deg2rad(10):
                raise Stop("residual")
            rec.update(down=1, tcp_x=pos[0], tcp_y=pos[1], tcp_z=pos[2], final_axis=axis)
    a.go("VERIFY_GRASP")
    a.c.grasp = lift.gate("finished", log, goal.width * 1000, [])
    if a.c.grasp != "bilateral_candidate":
        raise Stop(a.c.grasp)
    rec["admitted"] = 1
    a.jaw = t.d.qpos[t.qa[5]]
    a.observed(grasp=a.c.grasp)
    state = fb.Robot.read(t)
    # Recover the existing verified lift path, replacing only its cube proxy.
    from unittest.mock import patch

    with patch.object(
        arm, "preview", lambda p, s, u, g, closing: preview(p, s, u, g, request, closing, True)
    ):
        path, why = lift.ctl.vertical(p, state, goal, 2)
    if why != "clear":
        raise Stop("lift_" + why)
    a.go("LIFT")
    a.authorize(path[:60])
    audit_lift(a, path, request)
    rec["end_hold"] = 1
    return goal, state


class Log(Stream):
    def mj_step(self, m, d):
        if d is self.t.d and self.steps >= 18000:
            raise Stop("horizon")
        super().mj_step(m, d)
        if d is self.t.d and self.steps % 20 == 0:
            row = self.frames[-1]
            row["peak"] = max(self.last_force)
            # No body identity fed back into the controller.
            if self.manager.c.state in ("APPROACH", "DESCEND", "GRASP"):
                target = d.body(self.manager.request)
                row.update(audit_pos=target.xpos.copy(), audit_rot=target.xmat.copy())
            ids = lift.old.sensed(self.t, True)[2]
            row["same"] = int(m.body(self.manager.request).id in ids[0] & ids[1])


def save(a, props):
    names = [o["name"] for o in props]
    arr = np.array([*a.tape.qpos, a.t.d.qpos.copy()])
    xyz = []
    for name in names:
        if name in cat.DESTS:
            b = a.t.d.body(name)
            xyz.append(np.tile(np.r_[b.xpos, b.xquat], (len(arr), 1)))
        else:
            addr = a.t.m.jnt_qposadr[a.t.m.joint(name + "_free").id]
            xyz.append(arr[:, addr : addr + 7])
    state = [x["fsm"] for x in a.tape.frames] + [a.c.state]
    assert len(state) == len(arr)
    np.savez_compressed(
        h.OUT / f"fleet_{a.seed}.npz",
        q=arr[:, a.t.qa],
        state=state,
        time=np.r_[np.arange(len(arr) - 1) * a.t.m.opt.timestep * 20, a.t.d.time],
        names=names,
        xyz=np.stack(xyz, axis=1),
        colors=[p["color"] for p in props],
        request=a.request,
        reason=a.rec["reason"],
        estimate=[a.rec.get(k, np.nan) for k in ("x", "y", "z")],
        track=a.rec.get("track", -1),
        force=[[r["left"], r["right"]] for r in a.tape.frames],
    )


def episode(args, key, tracks, proposals, allowed, saved):
    mode, name, seed = key
    pilot = mode in ("mixed", "twin")
    a = (WithNeighbor if pilot else Task)(*args, seed)
    a.request, a.high = name, args[0].high
    a.tape = Log(a.t, a)
    t = a.t
    tic = perf_counter()
    props = layout(mode, name, seed)
    t.configure(seed, False)
    t.place(props)
    parts = np.array([np.r_[t.d.body(o["name"]).xpos, t.d.body(o["name"]).xquat] for o in props])
    rec = a.rec = dict(
        seed=seed,
        mode=mode,
        name=name,
        selected=0,
        plan=0,
        approach=0,
        down=0,
        admitted=0,
        end_hold=0,
        lift=0,
        hold=0,
        drop=0,
        reason="",
        collision=0,
        scene=hashlib.sha256(parts.astype("<f8").tobytes()).hexdigest(),
    )
    rec.update(
        transfer=0,
        lower=0,
        opened=0,
        withdraw=0,
        vision=0,
        seated=0,
        physical=0,
        strict=0,
        home=0,
        verified=0,
        unexpected=0,
        complete=0,
    )
    t.mj = a.tape
    try:
        goal, closed = control(a, name, mode, tracks, proposals, allowed)
        if name in ("block", "brick", "can"):
            finish(a, goal, closed)
            rec["reason"] = "ended"
            if pilot:
                rescan(a)
        else:
            rec["reason"] = "hold_endpoint"
    except Stop as stop:
        rec.update(reason=str(stop), collision=int("collision" in str(stop)))
        a.halt(str(stop), a.sim)
    finally:
        t.mj = a.tape.api
    # Audit only. Error and success flags have no effect on the executed trajectory.
    matches = [i for i, o in enumerate(props) if o["name"] == name]
    err = None
    if matches:
        point = parts[matches[0], :3]
        if "x" in rec:
            err = np.linalg.norm(point[:2] - [rec["x"], rec["y"]]) * 1000
        rec.update(true_x=point[0], true_y=point[1], xy_mm=err)
    closed = [x for x in a.tape.frames if x["fsm"] == "GRASP"]
    wrong = bool(rec["selected"] and (err is None or err > 10 or mode in ("duplicate", "absent")))
    rec.update(
        steps=a.tape.steps,
        state=a.failure or a.c.state,
        duration=t.d.time,
        elapsed=perf_counter() - tic,
        wrong=int(wrong),
        peak=max((x.get("peak", 0) for x in closed), default=0),
        bilateral=int(len(closed) >= 3 and all(x.get("same") for x in closed[-3:])),
    )
    if pilot:
        j = next(i for i, o in enumerate(props) if o["name"] not in cat.DESTS and o["name"] != name)
        other = props[j]["name"]
        addr = t.m.jnt_qposadr[t.m.joint(other + "_free").id]
        xy = np.array([*a.tape.qpos, t.d.qpos])[:, addr : addr + 2]
        rec.update(
            other_mm=max(np.linalg.norm(xy - parts[j, :2], axis=1)) * 1000,
            episode_complete=0,
            assigned=2,
            second_dispatch=0,
        )
    rec["qualified"] = 0
    if closed and matches and any("audit_pos" in x for x in closed):
        from phase09_lift_audit import angle
        from scipy.spatial.transform import Rotation

        start = parts[matches[0]]
        R = Rotation.from_quat(np.roll(start[3:], -1)).as_matrix()
        rec["push_mm"] = (
            max(np.linalg.norm(x["audit_pos"] - start[:3]) for x in a.tape.frames if "audit_pos" in x)
            * 1000
        )
        rec["turn_deg"] = max(
            angle(x["audit_rot"].reshape(3, 3), R) for x in a.tape.frames if "audit_rot" in x
        )
        target = start[:3] + [0.0, 0.0, 0.0035]
        rec["tcp_mm"] = 1000 * np.linalg.norm(target - [rec["tcp_x"], rec["tcp_y"], rec["tcp_z"]])
        period = np.pi / 2 if name == "block" else np.pi
        yaw = np.arctan2(R[1, 0], R[0, 0])
        rec["axis_error_deg"] = (
            0.0 if name == "can" else abs(np.rad2deg(cam.geo.wrap(rec["final_axis"] - yaw, period)))
        )
        rec["qualified"] = int(
            rec["bilateral"]
            and rec["down"]
            and rec["admitted"]
            and rec["tcp_mm"] <= 5
            and rec["axis_error_deg"] <= 10
            and rec["push_mm"] <= 2
            and rec["turn_deg"] <= 5
            and not wrong
            and not rec["collision"]
        )
    if hasattr(a, "judge"):
        rec["correct"] = bins.score(props, a.first, "clear")["correct"]
        rec["post_correct"] = bins.score(props, a.second, "clear")["correct"]
        if a.judge.records:
            a.judge.finish(rec)
        rec["complete"] = int(
            rec["physical"] and rec["home"] and rec["verified"] and a.c.state == "COMPLETE"
        )
        rec["strict_complete"] = int(rec["complete"] and rec["strict"])
    signature = (name, mode, rec["reason"], rec["complete"])
    if pilot:
        rec["first_ok"] = int(rec["complete"] and rec["other_mm"] <= 2)
    if (
        signature not in saved
        or mode in ("legacy", "multiple", "by_id", "twin", "mixed")
        or a.tape.steps
    ):
        save(a, props)
        saved.add(signature)
    return rec


def worker(index):
    sleep(0.8 * index)
    split, allowed = sys.argv[1], sys.argv[2:]
    trials, tracks, proposals, saved = [], [], [], set()
    with rig() as args, args[0].mj.Renderer(args[0].m, height=576, width=768) as renderer:
        args[0].high = renderer
        if index == 0:
            info = dict(
                split=split,
                allowed=allowed,
                mujoco=args[0].mj.__version__,
                numpy=np.__version__,
                timestep=args[0].m.opt.timestep,
                hz=30,
                count=len(list(jobs(split))),
                sources={p.name: h.digest(p) for p in Path(".").glob("phase09_fleet*.py")},
            )
            (h.OUT / "fleet.json").write_text(json.dumps(info, indent=2))
        for key in list(jobs(split))[index::3]:
            row = episode(args, key, tracks, proposals, allowed, saved)
            trials.append(row)
            print(
                "fleet",
                *key,
                row["reason"],
                row["hold"],
                row["complete"],
                round(row["elapsed"], 2),
                flush=True,
            )
            if len(trials) % 5 == 1:
                h.write(f"worker{index}.csv", trials)
    return trials, tracks, proposals


if __name__ == "__main__":
    parallel(worker, ("trials", "tracks", "proposals"))
    with ZipFile(h.OUT / "fleet.zip", "w") as z:
        for file in sorted(h.OUT.glob("fleet_*.npz")):
            z.write(file, file.name)
