"""Two-track pilot. Original single-task success and a separate occupied-bin veto."""

import numpy as np

from phase09_fsm_task import Task, Stop, fb, arm, cam, bins
from phase09_fsm_repeat import incremental
from phase09_place_task import scan


class WithNeighbor(Task):
    """Run only the initial verified block task and rescan before any second dispatch."""

    def authorize(self, u, linear=True):
        # In addition to the unchanged 9m supervisor and swept plans, proxy all
        # remaining observations as columns. Also reserve 50 mm about the open TCP.
        s = fb.Robot.read(self.t)
        mj, m, d, _, (qa, ua, *_) = self.p.empty
        fb.scenes.reset(mj, m, d, qa, ua, arm.h.sample(0, "empty"))
        va = m.jnt_dofadr[m.actuator_trnid[ua, 0]]
        d.qpos[qa], d.qvel[va], d.qacc_warmstart[va], d.ctrl[ua] = s.q, s.velocity, s.warm, s.ctrl
        mj.mj_forward(m, d)
        ids = arm.paths.old.robot_ids(m)
        bounds = m.geom_aabb[ids]
        x = self.neighbor
        radius = np.linalg.norm(x.dimensions[:2]) / 2 + 0.012
        for cmd in u:
            before = d.ctrl[ua].copy()
            for j in range(20):
                d.ctrl[ua] = before + (cmd - before) * ((j + 1) / 20) if linear else cmd
                mj.mj_step(m, d)
                rot = d.geom_xmat[ids].reshape(-1, 3, 3)
                center = d.geom_xpos[ids] + np.einsum("ijk,ik->ij", rot, bounds[:, :3])
                half = np.einsum("ijk,ik->ij", abs(rot), bounds[:, 3:])
                near = abs(center[:, :2] - x.position[:2]) <= half[:, :2] + radius
                tcp = d.geom_xpos[self.p.pads].mean(0)
                if (
                    d.ncon
                    or d.warning.number.any()
                    or (near.all(1) & (center[:, 2] - half[:, 2] <= x.top[2] + 0.008)).any()
                    or (
                        np.linalg.norm(tcp[:2] - x.position[:2]) <= radius + 0.05
                        and tcp[2] <= x.top[2] + 0.058
                    )
                ):
                    raise Stop("neighbor_interference")
        super().authorize(u, linear)


def rescan(a):
    """No second release until a separately verified occupied-bin planner exists."""
    t, r = a.t, a.r
    for frame in range(3):
        now, _, *_ = cam.servo.watch.sample(t, r, a.model, a.seed, 900 + frame)
        current = a.history.update([o.item for o in now])
    remaining, why = cam.policy.choose(current, a.neighbor.class_name, a.neighbor.object_id)
    a.rec["remaining"] = why
    if remaining is not None:
        shift = np.linalg.norm(remaining.position - a.neighbor.position)
        a.rec["neighbor_track_mm"] = 1000 * shift
    _, (b, why) = bins.observe(t, r, a.seed, 907)
    loads = np.array([f["floor_n"] for f in a.tape.frames[-30:]])
    a.rec.update(
        next_bin=why,
        known_track=a.rec["track"],
        retained_n=loads.mean(),
        next_carry_allowed=int(max(loads) <= 0.02),
        second_dispatch=0,
    )
    if b is not None:
        points = np.vstack(scan.depths(t, r, a.seed, 91))
        inside = points[scan.edge(points, b) > 0.009]
        high = inside[(inside[:, 2] > 0.010) & (inside[:, 2] < 0.045)]
        floor = inside[(inside[:, 2] > 0.002) & (inside[:, 2] < 0.008)]

        def count(cloud, slot):
            return (np.linalg.norm(cloud[:, :2] - slot, axis=1) < 0.032).sum()

        slots = b.center + np.array([[0.055, 0], [-0.055, 0], [0, 0.055], [0, -0.055]])
        a.rec.update(
            raised_count=len(high),
            slots=sum(
                count(high, x) == 0 and count(floor, x) >= 30 and scan.edge(x, b) > 0.032 for x in slots
            ),
        )
    # Counterfactual only. Six signals over the measured pre-load, no physical second body.
    for kind, change in (
        ("known", 0.255),
        ("unknown", 0.255),
        ("moved", 0.255),
        ("drift", np.linspace(0, 0.255, 30)),
        ("missing", 0.0),
        ("hidden", 0.255),
    ):
        a.rec["advice_" + kind] = int(
            incremental(loads, loads + change, kind != "unknown", kind != "moved", kind != "hidden")
        )
