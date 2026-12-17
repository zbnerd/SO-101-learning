"""Domain-randomized RGB, calibration, depth and separate synthetic ground truth."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import phase09_table as scene
from phase09_table import cat, h, ins

SPLITS = {"train": (800000, 510), "validation": (810000, 102), "test": (820000, 204),
          "variant": (830000, 48), "unknown": (840000, 48), "partial": (850000, 34),
          "hidden": (860000, 34)}
MODES = ("rgb", "hsv", "depth")


def draw(split, seed, index):
    identity, count, pose, angle, size, paint, surface = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 7]).spawn(7)]
    domain = tuple(cat.VARIANTS) if split == "variant" else cat.UNKNOWN if split == "unknown" else cat.OBJECTS
    first = domain[index % len(domain)]
    other = [name for name in cat.OBJECTS if cat.class_id(name) != cat.class_id(first)]
    names = [first, *identity.choice(other, int(count.integers(0, 4)), replace=False)]
    if first in h.obj.ITEMS and len(names)>1 and identity.random() < .3:
        names[1] = "second_"+first
    side = pose.choice([-1., 1.])
    # Randomly assign targets to well-separated cells, not to class-specific slots.
    cells = pose.permutation([[.08,.13],[.25,.13],[.08,.30],[.25,.30]])*np.array([1.,side])
    cells += pose.uniform(-.01,.01,cells.shape)
    points = list(cells[:len(names)])
    if count.random() < .75:
        names.append(str(identity.choice(cat.DESTS)))
        points.append([pose.uniform(.10,.23), -side*pose.uniform(.18,.24)])
    colors = paint.integers(len(scene.PALETTE), size=len(names))
    if paint.random() < .35:
        colors[:] = colors[0]
    return [scene.prop(n, xy, c, angle.uniform(-np.pi, np.pi), size.uniform(.88, 1.12),
                       surface.choice(["cloth", "gloss"])) for n, xy, c in zip(names, points, colors, strict=True)]


def generate(t, renderer, seed, split, layout):
    q = t.configure(seed, True)
    clear_pixels = 0
    if split in ("partial", "hidden"):
        t.place(layout)
        _, _, camera, visible = t.capture(renderer, True)
        clear_pixels = int(np.isin(visible, t.geoms[layout[0]["name"]]).sum())
        # Static physical occluder is included in the empty reference as well.
        z = .18
        center = layout[0]["xy"]
        contact = center+(camera.origin[:2]-center)*(z/camera.origin[2])
        if split == "partial":
            contact[0] += .08
        t.m.geom("shade").pos[:] = [*contact, z]
        t.clear(q)
        t.mj.mj_forward(t.m, t.d)
    ref, empty, _ = t.capture(renderer)
    t.place(layout)
    rgb, depth, camera, ids = t.capture(renderer, True)
    labels = t.labels(ids, layout)
    pixels = int(np.isin(ids, t.geoms[layout[0]["name"]]).sum())
    if split == "partial" and not 3 <= pixels <= .85*clear_pixels:
        return
    if split == "hidden" and not (pixels == 0 and clear_pixels >= 5):
        return
    if split not in ("partial", "hidden") and (pixels < 5 or len(labels) != len(layout)):
        return
    row = dict(seed=seed, gt=labels, kind=split, focus=layout[0]["name"], count=len(layout),
               intensity=t.intensity, shadows=t.shadows, initial=q, camera=camera,
               visible=pixels, clear=clear_pixels)
    features = {}
    for mode in MODES:
        start = perf_counter()
        features[mode] = ins.extract(rgb, depth, ref, empty, camera, mode)
        row[mode+"_ms"] = 1000*(perf_counter()-start)
        for region in features[mode]:
            x, y, r, b = region["box"]
            region["crop"] = region.pop("mask")[y:b, x:r].copy()
    return rgb, features, row


def main():
    start = perf_counter()
    evidence, = h.INPUT.rglob("catalog.json")
    report = json.loads(evidence.read_text())
    assert report["passed"] and report["registry"] == h.digest(Path(cat.__file__))
    assert report["table"] == h.digest(Path(scene.__file__))
    t = scene.Table()
    seen, meta = set(), {}
    with t.mj.Renderer(t.m, height=192, width=256) as renderer:
        for split, (offset, count) in SPLITS.items():
            images, inputs, labels = [], [], []
            for seed in range(offset, offset+10000):
                layout = draw(split, seed, len(labels))
                sample = generate(t, renderer, seed, split, layout)
                if not sample:
                    continue
                rgb, proposals, row = sample
                key = hashlib.sha256(rgb).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                row["hash"] = key
                images.append(rgb)
                inputs.append(proposals)
                labels.append(row)
                if len(labels) % 100 == 0:
                    print(split, len(labels), flush=True)
                if len(labels) == count:
                    break
            assert len(labels) == count
            path = h.OUT/(split+"_multi.joblib")
            joblib.dump((np.stack(images), inputs, labels), path, compress=1)
            meta[split] = dict(frames=count, objects=sum(len(r["gt"]) for r in labels),
                               sha=h.digest(path), last_seed=seed)
            print(split, meta[split], flush=True)
    meta.update(source=h.digest(Path(__file__)), features=h.digest(Path(ins.__file__)),
                catalog=h.digest(evidence), seconds=perf_counter()-start)
    (h.OUT/"domain.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
