"""Kaggle CPU. Freeze all commands and preview them in an empty robot model before moving."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import phase09_select as select
import phase09_detection_scenes as scenes
from phase09_select import cat, h, policy, scene


def plan(banks, target, lo, hi):
    # The previously fixed cube center is replaced by the RGB-D estimate.
    goal = target.position+[0,0,.05]
    joints = []
    for model, point in zip(banks, [goal+[0,0,.055], goal], strict=True):
        if model.kneighbors(point[None])[0].max() > .035:
            return None
        joints.append(np.r_[model.predict(point[None])[0], .047, h.obj.OPEN])
    def interpolate(a,b,n):
        t = np.arange(1,n+1)[:,None]/n
        return a+(b-a)*t*t*(3-2*t)
    a,b = joints
    u = np.vstack([interpolate(h.HOME,a,40), interpolate(a,b,28), np.tile(b,(22,1))])
    return u if np.all((lo<=u) & (u<=hi)) else None


def robot_ids(m):
    return np.flatnonzero((m.body_rootid[m.geom_bodyid] == m.body("base").id)
                          & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))


def preview(empty, u, items):
    # Only the robot, table, and bounds reconstructed from masks are available.
    mj, m, d, _, (qa, ua, *_) = empty
    scenes.reset(mj, m, d, qa, ua, h.sample(0, "empty"))
    geoms = robot_ids(m)
    assert len(geoms) > 0
    bounds = m.geom_aabb[geoms]
    # Enclose each object in an axis-aligned square prism with conservative margins.
    centers = np.stack([o.position[:2] for o in items])
    radii = np.array([np.linalg.norm(o.dimensions[:2])/2+.012 for o in items])
    heights = np.array([o.top[2]+.008 for o in items])
    def collision():
        if d.ncon or d.warning.number.any():
            return True
        axes = d.geom_xmat[geoms].reshape(-1,3,3)
        xyz = d.geom_xpos[geoms]+np.einsum("ijk,ik->ij", axes, bounds[:,:3])
        size = np.einsum("ijk,ik->ij", abs(axes), bounds[:,3:])
        overlap = abs(xyz[:,None,:2]-centers) <= size[:,None,:2]+radii[None,:,None]
        return bool(np.any(overlap.all(axis=2) & ((xyz[:,2]-size[:,2])[:,None] <= heights)))
    if collision():
        return False
    for cmd in u:
        d.ctrl[ua] = cmd
        for _ in range(h.obj.SUBSTEPS):
            mj.mj_step(m,d)
            if collision():
                return False
    mj.mj_forward(m,d)
    return not collision()


def decide(items, sensor, request, requested_id, banks, empty):
    target, reason = policy.choose(items, request, requested_id)
    if target is None:
        return None, reason, None
    if any(o.status != "visible" or o.uncertainty_mm is None for o in items):
        return None, "uncertain_scene", None
    # Unassigned raised depth pixels are also obstacles, even without a class.
    _, depth, _, ref, _ = sensor
    if np.any((ref-depth > .002) & ~np.logical_or.reduce([o.mask for o in items])):
        return None, "unexplained_depth", None
    u = plan(banks, target, *empty[-1][2:])
    if u is None:
        return None, "unreachable", None
    if not preview(empty, u, items):
        return None, "path", None
    return u, "allow", target.position


def score(t, u, names, requested, position, seed):
    # The simulator object states are read only after the independent decision.
    d, m, mj = t.d, t.m, t.mj
    start = np.stack([d.body(n).xpos.copy() for n in names])
    i = names.index(requested)
    error = 1000*np.linalg.norm(position[:2]-start[i,:2])
    wrong = error > 10 or np.linalg.norm(start[:,:2]-position[:2], axis=1).argmin() != i
    pads = [m.geom(n).id for n in ("left_pad", "right_pad")]
    previous = d.geom_xpos[pads].mean(0)
    contacts = []
    root = m.body("base").id
    def observer(model, state):
        if state.ncon and np.any(model.body_rootid[model.geom_bodyid[state.contact.geom]] == root):
            contacts.append(state.time)
    log = []
    mj.set_mjcb_control(observer)
    try:
        for frame, cmd in enumerate(u, 1):
            d.ctrl[t.ua] = cmd
            mj.mj_step(m,d,nstep=h.obj.SUBSTEPS)
            mj.mj_forward(m,d)
            assert not d.warning.number.any()
            tcp = d.geom_xpos[pads].mean(0)
            delta = tcp-start[i]-[0,0,.05]
            shift = max(np.linalg.norm(d.body(n).xpos-a) for n, a in zip(names, start, strict=True))
            log.append(dict(seed=seed, frame=frame, x=tcp[0], y=tcp[1], z=tcp[2],
                            xy_mm=1000*np.linalg.norm(delta[:2]), dz_mm=1000*abs(delta[2]),
                            step_mm=1000*np.linalg.norm(tcp-previous), gap_mm=1000*h.gap_distance(m,d,pads),
                            shift_mm=1000*shift, collision=int(bool(contacts))))
            previous = tcp
            if contacts:
                break
    finally:
        mj.set_mjcb_control(None)
    ok = (not wrong and not contacts and len(log)==90
          and all(r["xy_mm"]<=20 and r["dz_mm"]<=15 and r["step_mm"]<=1 for r in log[-15:])
          and all(r["gap_mm"]>=30 and r["shift_mm"]<=2 for r in log))
    return dict(success=int(ok), wrong=int(wrong), collision=int(bool(contacts)), err_mm=error,
                final_xy_mm=log[-1]["xy_mm"], final_dz_mm=log[-1]["dz_mm"],
                gap_mm=min(r["gap_mm"] for r in log), shift_mm=max(r["shift_mm"] for r in log)), log


def run():
    evidence, = h.INPUT.rglob("selection.json")
    qualified = json.loads(evidence.read_text())
    assert qualified["wrong"] == 0 and qualified["interface"] == h.digest(Path(policy.__file__))
    assert qualified["source"] == h.digest(Path(select.__file__))
    model = policy.load()
    t = scene.Table()
    empty = scenes.setup()
    mj, m, _, _, (qa, *_ ) = empty
    pads = [m.geom(n).id for n in ("left_pad", "right_pad")]
    banks = [h.bank(mj, m, qa, pads, tilt)[0] for tilt in (.44,.16)]
    rows, trace = [], []
    eligible = qualified["eligible"]
    with mj.Renderer(t.m, height=192, width=256) as renderer:
        for stage in ("solo", "multiple"):
            passed = []
            for request in eligible:
                group = []
                count = 30 if stage == "solo" and request == "block" else 10
                for j in range(count):
                    time = perf_counter()
                    seed = 6000+j if count == 30 else (970000 if stage=="solo" else 980000)+100*cat.NAMES.index(request)+j
                    rng = np.random.default_rng(seed)
                    xy = h.sample(seed,"single")["objects_xy"][1]
                    side = np.sign(xy[1])
                    color = int(rng.integers(7))
                    props = [scene.prop(request, xy, color, rng.uniform(-np.pi,np.pi))]
                    if stage == "multiple":
                        other = str(rng.choice([n for n in cat.OBJECTS if n!=request]))
                        props += [scene.prop(other, [.33, .275*side], color, rng.uniform(-np.pi,np.pi)),
                                  scene.prop(cat.DESTS[j%2], [.155,-.205*side], int(rng.integers(7)))]
                    items, sensor, sense_ms = select.observe_sequence(t, renderer, props, seed, model, random=False)
                    u, reason, position = decide(items, sensor, request, None, banks, empty)
                    info = dict(stage=stage, seed=seed, request=request, count=len(props), command=int(u is not None),
                                reason=reason, success=0, wrong=0, collision=0, sensor_ms=sense_ms,
                                decision_ms=1000*(perf_counter()-time))
                    if u is not None:
                        values, log = score(t, u, [p["name"] for p in props], request, position, seed)
                        trace.extend(log)
                        info.update(values)
                    info["total_ms"] = 1000*(perf_counter()-time)
                    group.append(info)
                rows.extend(group)
                success = sum(r["success"] for r in group)
                if success >= .9*count and not any(r["wrong"] or r["collision"] for r in group):
                    passed.append(request)
                print(stage,request,success,count,flush=True)
            eligible = passed
            h.write("reaches.csv", rows)
            if trace:
                h.write("multi_motion.csv", trace)
    summary = dict(source=h.digest(Path(__file__)), qualification=h.digest(evidence), passed=eligible,
                   attempts=len(rows), samples=len(trace), csv=h.digest(h.OUT/"reaches.csv"))
    (h.OUT/"reach.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    run()
