"""Shape-dependent proposals, independent collision proxy and isolated physical judge."""

import numpy as np
from phase09_lift import arm, h, audit, Target
from phase09_prepose import axes

geo = arm.geo


def candidates(obs, seed, out, rec):
    top = obs.item.top[2]
    pts = obs.xyz[obs.xyz[:, 2] > 0.55 * top, :2]
    options = geo.proposals(obs)
    if len(pts) >= 5:
        pca, yaw, center = axes(pts)
        rec.update(pca=pca, mar=yaw, center_x=center[0], center_y=center[1])
    for c in options:
        out.append(
            dict(
                seed=seed,
                track=c.track,
                key=c.key,
                x=c.pre[0],
                y=c.pre[1],
                z=c.pre[2],
                axis=c.yaw,
                opening_mm=1000 * c.width,
                quality=c.score,
                reason=c.reason,
            )
        )
    return [c for c in options if c.reason == "ready"]


def goal_for(obs, candidate):
    name = obs.item.class_name
    if name not in ("block", "brick", "can", "glasses"):
        return None
    surf = obs.xyz[obs.xyz[:, 2] > obs.item.top[2] - 0.002]
    if len(surf) < 10:
        return None
    _, yaw, center = axes(surf[:, :2])
    top = np.median(surf[:, 2])
    if name == "can":
        # The cylinder is axially symmetric. Use its full measured width, not a chord.
        yaw = candidate.yaw
    elif name == "block":
        yaw = candidate.yaw + geo.wrap(yaw - candidate.yaw, np.pi / 2)
    else:
        if name == "glasses":
            pts = obs.xyz[obs.xyz[:, 2] > top * 0.55, :2]
            yaw, _, center = axes(pts)
        yaw = candidate.yaw + geo.wrap(yaw + np.pi / 2 - candidate.yaw)
    if abs(yaw - candidate.yaw) > 0.15:
        return None
    if name == "glasses" and candidate.key != 0:
        return None
    width = (
        top
        if name == "block"
        else np.ptp((surf[:, :2] - center) @ geo.direction(yaw)) + getattr(obs, "pixel_pitch", 0.004)
    )
    if not 0.012 <= width <= geo.OPEN_M - 0.006:
        return None
    return Target(center, yaw, width, top)


def preview(p, state, u, target, name, closing, lifting=False):
    """Per-substep independent forward model. No scene objects or labels copied."""
    if u is None:
        return "ik"
    if not np.all((p.lo <= u) & (u <= p.hi)):
        return "range"
    if (arm.rates(state.ctrl, u) > arm.MAX_RATE).any():
        return "rate"
    mj, m, d, _, (qa, ua, *_) = p.empty
    arm.paths.scenes.reset(mj, m, d, qa, ua, h.sample(0, "empty"))
    va = m.jnt_dofadr[m.actuator_trnid[ua, 0]]
    d.qpos[qa], d.qvel[va], d.ctrl[ua] = state.q, state.velocity, state.ctrl
    d.qacc_warmstart[va] = state.warm
    mj.mj_forward(m, d)
    proxy = mj.MjData(m)
    proxy.qpos[:] = d.qpos
    g = m.geom("bridge" if name == "glasses" else name + "_shape").id
    a = target.yaw * 0.5
    proxy.joint(name + "_free").qpos[:] = [*target.xy, target.top * 0.5, np.cos(a), 0, 0, np.sin(a)]
    nominal = m.geom_size[g] * 2
    height = nominal[1] if name == "can" else nominal[2] + (0.004 if name == "glasses" else 0.0)
    if abs(target.width - nominal[0]) > 0.004 or abs(target.top - height) > 0.004:
        return "proxy_size"
    robot = arm.paths.old.robot_ids(m)
    if closing:
        proxy.qvel[va] = state.velocity
        proxy.ctrl[ua] = state.ctrl
        proxy.qacc_warmstart[va] = state.warm
        mj.mj_forward(m, proxy)
    for cmd in u:
        prev = d.ctrl[ua].copy()
        for j in range(h.obj.SUBSTEPS):
            actual = prev + (cmd - prev) * ((j + 1) / 20) if lifting else cmd
            d.ctrl[ua] = actual
            mj.mj_step(m, d)
            if d.ncon or d.warning.number.any():
                return "table_or_self"
            if closing:
                proxy.ctrl[ua] = actual
                mj.mj_step(m, proxy)
                if proxy.warning.number.any():
                    return "proxy_warning"
            else:
                proxy.qpos[qa] = d.qpos[qa]
                mj.mj_fwdPosition(m, proxy)
            for i, k in proxy.contact.geom:
                if i not in robot and k not in robot:
                    continue
                if closing and ((i == g and k in p.pads) or (k == g and i in p.pads)):
                    continue
                return "proxy"
    return "clear"


class Label:
    """Alias query paths in the 9j read-only scorer. Never mutate model or dynamics."""

    def __init__(self, source, name):
        self.source, self.name = source, name

    def __getattr__(self, key):
        if key in ("d", "m"):
            return Label(getattr(self.source, key), self.name)
        if key == "mj":
            return Label(getattr(self.source, key), self.name)
        return getattr(self.source, key)

    def body(self, name):
        return self.source.body(self.name if name == "block" else name)

    def joint(self, name):
        return self.source.joint(self.name + "_free" if name == "block_free" else name)

    def mj_contactForce(self, m, d, *args):
        return self.source.mj_contactForce(m.source, d.source, *args)


def audit_lift(a, path, request):
    t, data = a.t, []
    d = t.d
    judge = Label(t, request)
    origin = (d.body(request).xpos[2], t.tcp(), audit.relative(judge.d))
    try:
        for i, cmd in enumerate(path):
            if i == 60:
                a.hold(path[i:])
            prev = d.ctrl[t.ua].copy()
            for j in range(20):
                d.ctrl[t.ua] = prev + (cmd - prev) * ((j + 1) / 20)
                t.mj.mj_step(t.m, d)
                data.append(audit.label(judge, origin))
            t.mj.mj_forward(t.m, d)
        data.append(audit.label(judge, origin))
    finally:
        if data:
            a.rec.update(audit.classify(data, 60, a.s.latched, t.m.opt.timestep, origin[0] * 1000))
