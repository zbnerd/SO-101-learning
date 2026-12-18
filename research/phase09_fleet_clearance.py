"""9o CPU audit. V3 control is unchanged. No score may authorize a motion."""

from copy import copy
import json
from pathlib import Path
from time import sleep
from unittest.mock import patch

import numpy as np

import phase09_fleet as fleet
import phase09_fleet_place as place


def audit(t, pl, b, state, u, scene, observed):
    """Compare clearance on an independent empty-hand predictor after the run."""
    p = pl.p
    m, mj, d = p.m, p.mj, copy(p.d)
    ua = p.empty[-1][1]
    va = m.jnt_dofadr[m.actuator_trnid[ua, 0]]
    d.qpos[p.qa] = state.q
    d.qvel[va] = state.velocity
    d.qacc_warmstart[va] = state.warm
    d.ctrl[ua] = state.ctrl
    mj.mj_forward(m, d)
    ids = [int(x) for x in pl.robot[pl.mount] if x not in p.pads]
    frames = []
    for cmd in u:
        prev = d.ctrl[ua].copy()
        for j in range(20):
            d.ctrl[ua] = prev + (cmd - prev) * ((j + 1) / 20)
            mj.mj_step(m, d)
            assert not (d.ncon or d.warning.number.any())
            frames.append(np.column_stack((d.geom_xpos[ids], d.geom_xmat[ids])))
    frames = np.array(frames)
    actual = t.geom("can_shape")
    xyz, R = actual.xpos.copy(), actual.xmat.copy().reshape(3, 3)
    xyz0 = np.r_[scene["xy"], b.floor + pl.half[2]]
    U = np.eye(3)
    U[:2, :2] = scene["R"]
    shape = copy(m)
    box_id = shape.geom("block_shape").id
    can_id = shape.geom("can_shape").id
    half = shape.geom_size[can_id, [0, 0, 1]]
    shape.geom_size[box_id] = half
    shape.geom_rbound[box_id] = np.linalg.norm(half)

    # The old conservative shell bound uses one effective separating axis.
    # Change position and size independently on the identical hand trajectory.
    def shell(center, radii):
        best, link, when = np.inf, 0, 0
        for i, k in enumerate(ids):
            vertices = place.motion.points_for(p, k)
            if len(vertices) > 16:
                vertices = vertices[place.ConvexHull(vertices).vertices]
            for a in range(0, len(frames), 100):
                batch = frames[a : a + 100, i]
                pts = (
                    vertices @ batch[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
                    + batch[:, None, :3]
                )
                local = (pts - center) @ U
                gap = (np.maximum(local.min(1), -local.max(1)) - radii).max(1)
                j = np.argmin(gap)
                if gap[j] < best:
                    best, link, when = gap[j], k, a + int(j)
        return best * 1000, link, when

    # Query collision geometry without stepping or changing the live scene.
    dq = mj.MjData(shape)

    def distance(id_, center, rot):
        dq.geom_xpos[id_] = center
        dq.geom_xmat[id_] = rot.ravel()
        best, link, when = np.inf, 0, 0
        for frame, batch in enumerate(frames):
            dq.geom_xpos[ids] = batch[:, :3]
            dq.geom_xmat[ids] = batch[:, 3:]
            for k in ids:
                gap = mj.mj_geomDistance(shape, dq, k, id_, 0.15, None)
                if gap < best:
                    best, link, when = gap, k, frame
        return best * 1000, link, when

    row = dict(
        frames=len(frames),
        center_xy_mm=np.linalg.norm(xyz0[:2] - xyz[:2]) * 1000,
        center_z_mm=(xyz0[2] - xyz[2]) * 1000,
        width_mm=pl.half[0] * 2000,
        depth_mm=pl.half[1] * 2000,
        height_mm=pl.half[2] * 2000,
        margin_mm=0.75 + observed["step_bound"],
        alarm=int(not place.safe(observed)),
    )
    for name, (gap, k, when) in {
        "measured": shell(xyz0, pl.half),
        "size_only": shell(xyz0, half),
        "center_only": shell(xyz, pl.half),
        "corrected": shell(xyz, half),
        "box": distance(box_id, xyz, U),
        "cylinder": distance(can_id, xyz, U),
        "true_pose": distance(can_id, xyz, R),
    }.items():
        row[name + "_mm"] = gap
        row[name + "_index"] = int(k)
        row[name + "_body"] = m.body(m.geom_bodyid[k]).name
        row[name + "_t"] = (when + 1) / 600
    assert abs(observed["pred_body"] - row["measured_mm"]) < 1.0e-6
    return row


def worker(index):
    sleep(index * 0.8)
    rows = []
    contacts = []
    original = place.shape_sweep
    with (
        fleet.rig() as args,
        args[0].mj.Renderer(args[0].m, height=576, width=768) as renderer,
    ):
        args[0].high = renderer
        if index == 0:
            meta = dict(
                mujoco=args[0].mj.__version__,
                hz=30,
                timestep=args[0].m.opt.timestep,
                numpy=np.__version__,
                n=11,
                sources={
                    p.name: fleet.h.digest(p)
                    for p in Path(".").glob("phase09_fleet*.py")
                },
            )
            (fleet.h.OUT / "clearance.json").write_text(json.dumps(meta, indent=2))
        for seed in range(3200100 + index, 3200110, 3):
            snapshots = []

            def record(*params):
                observed = original(*params)
                # Snapshot only, evaluated after terminal state.
                pl, b, state, u, scene = params
                proxy = copy(pl)
                proxy.p = copy(pl.p)
                proxy.p.d = copy(pl.p.d)
                snapshots.append(
                    (copy(args[0].d), proxy, b, state, u.copy(), scene, dict(observed))
                )
                return observed

            with patch.object(place, "shape_sweep", record):
                row = fleet.episode(args, ("solo", "can", seed), [], [], ["can"], set())
            assert len(snapshots) == row["opened"]
            if snapshots:
                row.update(audit(*snapshots[0]))
            print(
                "clearance",
                seed,
                row["reason"],
                row.get("pred_body"),
                row.get("true_pose_mm"),
                flush=True,
            )
            rows.append(row)
            fleet.h.write(f"p{index}.csv", rows)
        if index == 1:
            problem = fleet.episode(
                args, ("twin", "block", 3203105), [], [], ["block"], set()
            )
            t = args[0]
            for i, pair in enumerate(t.d.contact.geom):
                g, k = pair
                if t.m.body("base").id not in t.m.body_rootid[t.m.geom_bodyid[pair]]:
                    continue
                wrench = np.zeros(6)
                t.mj.mj_contactForce(t.m, t.d, i, wrench)
                contacts.append(
                    dict(
                        seed=3203105,
                        reason=problem["reason"],
                        scene=problem["scene"],
                        t=t.d.time,
                        a=t.m.body(t.m.geom_bodyid[g]).name,
                        a_geom=t.m.geom(g).name,
                        a_id=g,
                        b=t.m.body(t.m.geom_bodyid[k]).name,
                        b_geom=t.m.geom(k).name,
                        b_id=k,
                        force_n=wrench[0],
                        gap_mm=t.d.contact[i].dist * 1000,
                        side_mm=problem["other_mm"],
                        pad=int(g in t.pads or k in t.pads),
                    )
                )
            print("two cube replay", problem["reason"], len(contacts), flush=True)
            fleet.h.write("counterpart.csv", [problem])
    return rows, contacts


if __name__ == "__main__":
    fleet.parallel(worker, ("clearance", "offending_contact"))
