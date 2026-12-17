"""Frozen 9d/9e gate -> unmodified 9c k-NN and open-jaw hover. Kaggle CPU."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

import phase09_detection_scenes as scenes
import phase09_hover as h
import phase09_localize as loc
import phase09_yolo as yolo

GUARD = "2fd2c8f6fc37f5ab4467e72b567fe404f166d0f8e0041a26ec96c83c8b613ff8"
HOVER = "6d222dd641434a474d57aea6887d542485ffd224365f71095e935987a4679f64"


def frozen():
    path, = h.INPUT.rglob("localization.json")
    evidence = json.loads(path.read_text())
    assert evidence["gate"] and evidence["source"] == h.digest(Path(loc.__file__))
    assert evidence["sha256"] == h.digest(path.with_name("permission.csv"))
    assert evidence["guard"] == GUARD == h.digest(path.with_name("guard.joblib"))
    assert HOVER == h.digest(Path(h.__file__))
    net, cuts, sha = loc.model()
    assert sha == evidence["checkpoint"] and cuts == evidence["cuts"]
    return net, cuts, joblib.load(path.with_name("guard.joblib")), h.digest(path)


def command(rgb, tcp, paired, detector, banks, lo, hi):
    net, cuts, guard = detector
    boxes, = yolo.predict(net, rgb[None])
    estimate, reason = loc.permission(rgb, boxes, cuts, guard, paired)
    if estimate is None:
        return None, dict(reason=reason)
    cube, dest = estimate
    actions, radii = h.plan(banks, cube[:2], tcp)
    details = dict(pred_x=cube[0], pred_y=cube[1], pred_z=cube[2], radius_m=max(radii))
    if paired:
        details.update(dest_x=dest[0], dest_y=dest[1], dest_z=dest[2])
    if actions is None:
        return None, dict(reason="neighbors", **details)
    if actions.shape != (90, 6) or not np.all((lo <= actions) & (actions <= hi)):
        return None, dict(reason="limits", **details)
    return actions, dict(reason="allow", **details)


def main():
    start = perf_counter()
    net, cuts, guard, artifact = frozen()
    mj, m, d, opts, (qa, ua, lo, hi) = scenes.setup()
    pads = [m.geom(x).id for x in ("left_pad", "right_pad")]
    banks, _, counts = zip(*(h.bank(mj, m, qa, pads, tilt) for tilt in (.44, .16)))
    assert counts == (43366, 29088), counts
    report = dict(source=h.digest(Path(__file__)), hover=HOVER, localization=artifact,
                  guard=GUARD, mujoco=mj.__version__, bank=counts, setup_s=perf_counter()-start)
    print("Control ready", report, flush=True)
    cases = [(*item, False) for item in scenes.LEGACY] + [("pair", 610000, 30, True)]
    rows, motion = [], []
    # Read-only contact scoring. Commands are generated before installing this observer.
    bin_id = m.body("bin").id
    base = m.body("base").id
    def observe(model, state):
        if state.ncon:
            bodies = model.geom_bodyid[state.contact.geom]
            if np.any((bodies == bin_id).any(axis=1) &
                      (model.body_rootid[bodies] == base).any(axis=1)):
                contact_times.add(float(state.time))
    with mj.Renderer(m, height=h.HEIGHT, width=h.WIDTH) as renderer:
        for kind, first, n, paired in cases:
            for seed in range(first, first+n):
                scene = (scenes.layout("pair", seed, np.random.default_rng(seed))
                         if paired else h.sample(seed, kind))
                scenes.reset(mj, m, d, qa, ua, scene)
                rgb = scenes.render(renderer, mj, d, opts)
                tcp = d.geom_xpos[pads].mean(0)
                begin = perf_counter()
                actions, details = command(rgb, tcp, paired, (net, cuts, guard), banks, lo, hi)
                row = dict(seed=seed, kind=kind, commanded=actions is not None, success=False,
                           plan_ms=1000*(perf_counter()-begin), **details)
                # Score after locking the complete command sequence.
                target = d.body("block").xpos.copy()
                if kind in ("single", "pair"):
                    row.update(true_x=target[0], true_y=target[1])
                if actions is not None:
                    row["err_mm"] = 1000*np.linalg.norm(target[:2]-[row["pred_x"], row["pred_y"]])
                    if paired:
                        row["bin_mm"] = 1000*np.linalg.norm(d.body("bin").xpos[:2]-
                                                           [row["dest_x"], row["dest_y"]])
                    contact_times = set()
                    mj.set_mjcb_control(observe)
                    try:
                        metrics, samples = h.rollout(mj, m, d, qa, ua, pads, actions, target, seed)
                    finally:
                        mj.set_mjcb_control(None)
                    row.update(metrics, bin_contact=bool(contact_times))
                    row["success"] = bool(metrics["success"] and not contact_times)
                    motion.extend(samples)
                rows.append(row)
            block = rows[-n:]
            report[kind] = dict(attempts=n, commands=sum(r["commanded"] for r in block),
                                success=sum(r["success"] for r in block))
            print(kind, report[kind], flush=True)
    report["total_s"] = perf_counter()-start
    h.write("approach.csv", rows)
    if motion:
        h.write("trace.csv", motion)
        report["trace"] = h.digest(h.OUT/"trace.csv")
    report["cases"] = h.digest(h.OUT/"approach.csv")
    (h.OUT/"approach.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
