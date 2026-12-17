"""Independent image-side ID request. The simulator IDs can only score a frozen plan."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import phase09_multi_reach as reach
from phase09_multi_reach import h, scene, select, policy, scenes


def decide(items, sensor, side, banks, empty):
    candidates = sorted((o for o in items if o.class_name == "block"), key=lambda o:o.bbox[0])
    _, class_only = policy.choose(items, "block")
    if len(candidates) != 2 or class_only != "need_id":
        return None, "pair_missing", None, None
    if candidates[0].bbox[2] >= candidates[1].bbox[0]:
        return None, "ambiguous_side", None, None
    selected_id = candidates[side].object_id
    return (*reach.decide(items, sensor, "block", selected_id, banks, empty), selected_id)


def main():
    manifest, = h.INPUT.rglob("reach.json")
    prior = json.loads(manifest.read_text())
    assert prior["source"] == h.digest(Path(reach.__file__)) and "block" in prior["passed"]
    model = policy.load()
    t, empty = scene.Table(), scenes.setup()
    mj, m, _, _, (qa, *_) = empty
    pads = [m.geom(n).id for n in ("left_pad", "right_pad")]
    banks = [h.bank(mj, m, qa, pads, tilt)[0] for tilt in (.44,.16)]
    rows, trace = [], []
    with mj.Renderer(t.m, height=192, width=256) as renderer:
        for j in range(10):
            start = perf_counter()
            seed = 990000+j
            side = j%2
            rng = np.random.default_rng(seed)
            color = int(rng.integers(7))
            names = ["block","second_block"]
            rng.shuffle(names)
            props = [scene.prop(n,[rng.uniform(.14,.18), s*rng.uniform(.12,.16)],color,rng.uniform(-3,3))
                     for n,s in zip(names,(-1,1),strict=True)]
            props.append(scene.prop("round_bin" if (j//2)%2 else "square_bin", [.34,.29],color))
            items, sensor, ms = select.observe_sequence(t, renderer, props, seed, model, random=False)
            u, reason, position, track = decide(items, sensor, side, banks, empty)
            row = dict(stage="by_id", seed=seed, request="block", count=3, side=("left","right")[side],
                       track=track, command=int(u is not None), reason=reason, success=0, wrong=0, collision=0,
                       sensor_ms=ms, decision_ms=1000*(perf_counter()-start))
            if u is not None:
                # The ID image ranks the two true silhouettes only after the decision.
                ids = t.capture(renderer, truth=True)[3]
                order = sorted(names, key=lambda n: np.nonzero(np.isin(ids,t.geoms[n]))[1].min())
                row["expected"] = order[side]
                stats, log = reach.score(t, u, [p["name"] for p in props], order[side], position, seed)
                row.update(stats)
                trace.extend(log)
            row["total_ms"] = 1000*(perf_counter()-start)
            rows.append(row)
    h.write("by_id.csv", rows)
    if trace:
        h.write("id_motion.csv", trace)
    passed = sum(r["success"] for r in rows)>=9 and not any(r["wrong"] or r["collision"] for r in rows)
    result = dict(source=h.digest(Path(__file__)), passed=passed, samples=len(trace),
                  csv=h.digest(h.OUT/"by_id.csv"))
    (h.OUT/"by_id.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
