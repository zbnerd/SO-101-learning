"""Diagnostic only. Freeze all five detectors. Compare matched no-motion controls."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

import phase09_color_selection as colors
import phase09_multi_reach as motion
import phase09_multiscore as score
from phase09_multi_reach import h, cat, scene


@torch.inference_mode()
def focus():
    torch.set_num_threads(2)
    models = colors.load()
    depth, _, cut = motion.policy.load()
    models["depth"] = depth, cut
    results = []
    for split in ("variant", "unknown", "partial"):
        rgb, features, rows = score.data(split)
        for image, sample, r in zip(rgb, features, rows, strict=True):
            truth = r["gt"]
            focal, = [i for i, obj in enumerate(truth) if obj["name"] == r["focus"]]
            for method, (model, cutoff) in models.items():
                if method in sample:
                    p = score.ins.classify(model, sample[method])
                else:
                    p, = colors.yolo.decode(model(torch.from_numpy(image[None])))
                matches = dict((j, i) for i, j in score.assign(p, truth, cutoff))
                i = matches[focal]
                name = "miss" if i is None else cat.NAMES[int(p[i,5])]
                ok = int(i is not None and p[i,5] == truth[focal]["cls"])
                results.append(dict(method=method, split=split, seed=r["seed"], shape=r["focus"],
                                    pixels=r["visible"], predicted=name, correct_known=ok,
                                    unknown_as_known=int(split=="unknown" and i is not None)))
    h.write("focus.csv", results)


def control():
    manifest, = h.INPUT.rglob("reach.json")
    path = manifest.with_name("reaches.csv")
    assert json.loads(manifest.read_text())["csv"] == h.digest(path)
    t = scene.Table()
    d, m, mj = t.d, t.m, t.mj
    root = m.body("base").id
    result = []
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["command"] != "1":
                continue
            seed, name = int(row["seed"]), row["request"]
            rng = np.random.default_rng(seed)
            xy = h.sample(seed, "single")["objects_xy"][1]
            side = np.sign(xy[1])
            color = int(rng.integers(7))
            props = [scene.prop(name, xy, color, rng.uniform(-np.pi,np.pi))]
            if row["stage"] == "multiple":
                other = str(rng.choice([n for n in cat.OBJECTS if n!=name]))
                props += [scene.prop(other, [.33, .275*side], color, rng.uniform(-np.pi,np.pi)),
                          scene.prop(cat.DESTS[seed%2], [.155,-.205*side], int(rng.integers(7)))]
            t.configure(seed, False)
            t.place(props)
            names = [p["name"] for p in props]
            start = np.stack([d.body(n).xpos.copy() for n in names])
            moved = np.zeros(len(names))
            touch = False
            for _ in range(90):
                mj.mj_step(m,d,nstep=h.obj.SUBSTEPS)
                mj.mj_forward(m,d)
                assert not d.warning.number.any()
                now = np.stack([d.body(n).xpos for n in names])
                moved = np.maximum(moved, 1000*np.linalg.norm(now-start, axis=1))
                if d.ncon and np.any(m.body_rootid[m.geom_bodyid[d.contact.geom]] == root):
                    touch = True
            result.append(dict(stage=row["stage"], seed=seed, request=name, max_item=names[moved.argmax()],
                               idle_mm=moved.max(), reach_mm=row["shift_mm"], touch_at_30hz=int(touch),
                               success=row["success"]))
    h.write("idle.csv", result)


if __name__ == "__main__":
    focus()
    control()
    manifest = {k:h.digest(h.OUT/(k+".csv")) for k in ("idle","focus")}
    manifest["source"] = h.digest(Path(__file__))
    (h.OUT/"audit.json").write_text(json.dumps(manifest, indent=2)+"\n")
