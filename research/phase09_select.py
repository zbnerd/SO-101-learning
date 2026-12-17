"""Independent, no-motion selection check. Repeated stationary views with depth noise."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import phase09_scene_view as policy
import phase09_table as scene
from phase09_table import h, cat

METHODS = ("score", "mask", "temporal", "cross")


def observe_sequence(t, renderer, layout, seed, model, cover=None, random=True):
    q = t.configure(seed, random)
    if cover is not None:
        _, _, camera = t.capture(renderer)
        xy = layout[0]["xy"]
        at = xy+(camera.origin[:2]-xy)*(.18/camera.origin[2])
        if cover == "partial":
            at[0] += .08
        t.m.geom("shade").pos[:] = [*at, .18]
        t.clear(q)
        t.mj.mj_forward(t.m, t.d)
    empty = {cam:t.capture(renderer,camera=cam)[:2] for cam in ("top","front")}
    t.place(layout)
    tracker = policy.Tracker()
    noise = np.random.default_rng(seed+301)
    start = perf_counter()
    def read(view):
        rgb, depth, camera = t.capture(renderer, camera=view)
        depth = depth+noise.normal(0, .00015, depth.shape)
        return rgb, depth, *empty[view], camera
    for _ in range(3):
        sensor = read("top")
        items = tracker.update(policy.observe(sensor, model))
    policy.crosscheck(items, read("front"))
    return items, sensor, 1000*(perf_counter()-start)


def arrangement(kind, index, seed):
    rng = np.random.default_rng(seed)
    name = cat.OBJECTS[index % len(cat.OBJECTS)]
    if kind == "unknown":
        name = cat.UNKNOWN[index%len(cat.UNKNOWN)]
    elif kind == "repeat":
        name = h.obj.ITEMS[index%4]
    side = rng.choice([-1,1])
    color = int(rng.integers(7))
    offset = rng.uniform(-.012,.012,2)
    props = [scene.prop(name, np.array([.17,.155*side])+offset, color, rng.uniform(-2,2))]
    other = "second_"+name if kind == "repeat" else rng.choice([n for n in cat.OBJECTS if n!=name])
    props.append(scene.prop(other, [.32,.28*side], color, rng.uniform(-2,2)))
    props.append(scene.prop(cat.DESTS[index%2], [.145,-.21*side], color))
    if kind == "absent":
        props.pop(0)
    return name, props


def main():
    model = policy.load()
    t = scene.Table()
    records = []
    with t.mj.Renderer(t.m, height=192, width=256) as renderer:
        for k, (kind, n) in enumerate((("normal",102),("repeat",24),("absent",34),("unknown",32),
                                       ("partial",34),("hidden",34))):
            for i in range(n):
                seed = 910000+k*1000+i
                request, props = arrangement(kind, i, seed)
                items, _, ms = observe_sequence(t, renderer, props, seed, model,
                                               kind if kind in ("partial","hidden") else None)
                # A user-selected track in a repeated class is the leftmost in the image.
                observed = [o for o in items if o.class_name == request]
                pick = min(observed, key=lambda o:o.bbox[0]) if observed else None
                for mode in METHODS:
                    target, state = policy.choose(items, request, method=mode)
                    class_decision = state
                    if kind == "repeat" and pick:
                        target, state = policy.choose(items, request, pick.object_id, mode)
                    # For unknowns test every possible wrong known request at that object.
                    if kind == "unknown":
                        allowed = [o for o in items if policy.eligible(o, mode)]
                        target = next((o for o in allowed if np.linalg.norm(o.position[:2]-props[0]["xy"])<.04), None)
                        state = "known_at_unknown" if target else "rejected"
                    success = False
                    err = None
                    if target is not None and kind in ("normal","repeat"):
                        goals = [p["xy"] for p in props if p["name"].removeprefix("second_") == request]
                        err = min(1000*np.linalg.norm(target.position[:2]-g) for g in goals)
                        success = err <= 10 and (kind != "repeat" or target.object_id == pick.object_id)
                    records.append(dict(method=mode, kind=kind, seed=seed, name=request, status=state,
                                        class_only=class_decision, allowed=int(target is not None),
                                        success=int(success), wrong=int(target is not None and not success),
                                        error_mm=err, observed=len(items), sensor_ms=ms))
            print(kind, sum(r["wrong"] for r in records if r["kind"]==kind and r["method"]=="cross"), flush=True)
    h.write("selection.csv", records)
    groups = []
    for mode in METHODS:
        for key in ("normal", "repeat", "absent", "unknown", "partial", "hidden"):
            subset = [r for r in records if r["kind"]==key and r["method"]==mode]
            groups.append(dict(method=mode, kind=key, n=len(subset), **{k:sum(r[k] for r in subset)
                               for k in ("allowed","success","wrong")}))
    h.write("selection_groups.csv", groups)
    final = [r for r in records if r["method"]=="cross"]
    unsafe = sum(r["wrong"] for r in final)
    eligible = [name for name in cat.OBJECTS if name in model[1] and not unsafe and
                sum(r["success"] for r in final if r["kind"]=="normal" and r["name"]==name) >= 5]
    summary = dict(source=h.digest(Path(__file__)), interface=h.digest(Path(policy.__file__)),
                   eligible=eligible, wrong=unsafe,
                   latency=np.percentile([r["sensor_ms"] for r in final],[50,95]).tolist())
    (h.OUT/"selection.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    main()
