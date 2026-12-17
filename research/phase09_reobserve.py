"""Moving-camera-depth diagnostics. Keep the workspace running and render a separate empty state."""
import copy
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import phase09_stable_reach as trial
from phase09_stable_reach import h, scene, select, paths, policy, prop
from phase09_observe_cost import TimedTable

VIEWS = ("top", "front")


class Table(TimedTable):
    depth_only = True

    def __init__(self):
        super().__init__()
        self.capture_ms = []
        trial.physics.configure(self, "multi_roll")
        self.pads = [self.m.geom(name).id for name in ("left_pad", "right_pad")]
        self.va = self.m.jnt_dofadr[self.m.actuator_trnid[self.ua, 0]]

    def place(self, layout):
        # Called once, between empty-workspace calibration and the first observation.
        self.blank = copy.copy(self.d)
        super().place(layout)

    def tcp(self):
        return self.d.geom_xpos[self.pads].mean(axis=0)

    def references(self, renderer, q):
        self.blank.qpos[self.qa] = q
        self.mj.mj_forward(self.m, self.blank)
        renderer.enable_depth_rendering()
        try:
            result = {}
            for view in VIEWS:
                renderer.update_scene(self.blank, camera=view, scene_option=self.opts)
                result[view] = renderer.render().copy()
            return result
        finally:
            renderer.disable_depth_rendering()

    def snapshot(self, renderer, seed, frame, sigma=.00015):
        readings = {}
        for index, view in enumerate(VIEWS):
            _, z, cam = self.capture(renderer, camera=view)
            rng = np.random.default_rng([seed, frame, index, 91])
            readings[view] = (z + rng.normal(0, sigma, z.shape), cam)
        return readings, self.references(renderer, self.d.qpos[self.qa])

    def label(self, renderer, name, view="top"):
        # Scoring after the observation. Never passed to the tracker.
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(self.d, camera=view, scene_option=self.opts)
            seg = renderer.render()
            return ((seg[..., 1] == self.mj.mjtObj.mjOBJ_GEOM)
                    & np.isin(seg[..., 0], self.geoms[name]))
        finally:
            renderer.disable_segmentation_rendering()


def detect(data, refs, model):
    def sensor(k):
        z, cam = data[k]
        return None, z, None, refs[k], cam
    items = policy.observe(sensor("top"), model)
    policy.crosscheck(items, sensor("front"))
    seen = np.zeros_like(refs["top"], dtype=bool)
    for item in items:
        seen |= item.mask
    orphan = int(np.sum((refs["top"]-data["top"][0] > .002) & ~seen))
    return items, orphan


def start(t, renderer, model, planner, seed):
    layout = [prop("block", seed)]
    items, sensor, _ = select.observe_sequence(t, renderer, layout, seed, model, random=False)
    u, position, info = trial.review(planner, items, sensor, "block", "knn", "center")
    return u, position, info, items


def regression(t, renderer, model, planner):
    src, = h.INPUT.rglob("stable_reach.csv")
    with src.open() as stream:
        prior = [r for r in csv.DictReader(stream) if r["name"] == "block" and r["version"] == "candidate"]
    assert len(prior) == 20
    results = []
    for r in prior:
        seed = int(r["seed"])
        u, position, info, _ = start(t, renderer, model, planner, seed)
        row = dict(seed=seed, status=info["status"], command=int(u is not None), success=0)
        if u is not None:
            scores, _ = trial.score(t, u, "block", position, seed, "center")
            row.update(scores)
            row["max_delta_mm"] = max(abs(scores[k]-float(r[k])) for k in
                                      ("final_xy_mm", "final_dz_mm", "shift_mm"))
        row["match"] = int(all(str(row[k]) == r[k] for k in ("command", "status", "success"))
                           and row.get("max_delta_mm", 0) < .001)
        results.append(row)
    h.write("reobserve_static.csv", results)
    assert all(r["match"] for r in results), results
    return h.digest(src)


def audit(t, renderer, seed, model, planner):
    u, prev, info, original = start(t, renderer, model, planner, seed)
    if u is None:
        return [dict(seed=seed, frame=0, reason=info["status"])]
    home = t.references(renderer, t.d.qpos[t.qa])
    initial = t.label(renderer, "block").sum()
    rows = []
    for frame, cmd in enumerate(u, 1):
        t.d.ctrl[t.ua] = cmd
        t.mj.mj_step(t.m, t.d, nstep=h.obj.SUBSTEPS)
        if frame % 6 and frame != 40:
            continue
        t.mj.mj_forward(t.m, t.d)
        stamp = t.d.time
        before = t.d.qpos.copy()
        now = perf_counter()
        data, refs = t.snapshot(renderer, seed, frame)
        capture_ms = 1000*(perf_counter()-now)
        for key, ref in [("home", home), ("pose", refs)]:
            now = perf_counter()
            items, orphan = detect(data, ref, model)
            detect_ms = 1000*(perf_counter()-now)
            near = [o for o in items if np.linalg.norm(o.position-prev) <= .015 and o.class_name == "block"]
            hit = near[0] if len(near) == 1 else None
            reason = ("unmatched" if hit is None else hit.status if hit.status != "visible" else
                      "unconfirmed" if not hit.confirmed else "unexplained" if orphan or len(items) != 1 else "ok")
            error = 1000*np.linalg.norm(hit.position-t.d.body("block").xpos) if hit else None
            rows.append(dict(seed=seed, frame=frame, reference=key, time_s=stamp, n=len(items),
                             orphan=orphan, reason=reason, error_mm=error,
                             correct=int(reason=="ok" and error <= 10), wrong=int(reason=="ok" and error > 10),
                             capture_ms=capture_ms, detect_ms=detect_ms))
        pixels = int(t.label(renderer, "block").sum())
        for r in rows[-2:]:
            r.update(pixels=pixels, initial_pixels=int(initial))
        assert stamp == t.d.time and np.array_equal(before,t.d.qpos)
    return rows


def pens(t, renderer, model):
    rows = []
    for seed in range(1060000,1060020):
        items, sensor, _ = select.observe_sequence(t, renderer, [prop("pen",seed)], seed, model, random=False)
        target, status = paths.view_gate(items, sensor, "pen")
        for item in items:
            rows.append(dict(seed=seed, status=status, name=item.class_name, surrounding=item.status,
                             front=int(item.confirmed), pixels=int(item.mask.sum()),
                             top_mm=1000*np.linalg.norm(item.position[:2]-t.d.body("pen").xpos[:2]),
                             front_pixels=int(t.label(renderer,"pen","front").sum())))
    h.write("pen_front.csv", rows)


def main():
    t, model = Table(), policy.load()
    planner = paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags = t.m.opt.enableflags
    planner.calibrate()
    rows = []
    with t.mj.Renderer(t.m, height=192, width=256) as renderer:
        prior = regression(t, renderer, model, planner)
        print("matched 20",flush=True)
        for seed in range(1100000,1100012):
            rows.extend(audit(t,renderer,seed,model,planner))
        h.write("reobserve.csv",rows)
        pens(t,renderer,model)
    result = dict(prior=prior, source=h.digest(Path(__file__)), bank_s=planner.bank_s,
                  metrics={f:h.digest(h.OUT/f) for f in ("reobserve.csv","pen_front.csv","reobserve_static.csv")})
    (h.OUT/"reobserve.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
