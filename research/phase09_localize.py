"""Kaggle CPU. Frozen YOLO, an RGB veto, held-out permission and pose checks."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from time import perf_counter
import joblib

import phase09_detection as det
import phase09_detection_scenes as scenes
import phase09_hover as h
import phase09_yolo as yolo

LIMITS = (10., 20.)  # p95 horizontal error in mm, cube and bin
NORMAL = det.NORMAL
HARD = ("absent", "hidden", "partial", "similar", "multi")


def model():
    torch.set_num_threads(2)
    path, = h.INPUT.rglob("grid_yolo.pt")
    report = json.loads(path.with_name("detection.json").read_text())
    assert report["source"] == h.digest(Path(yolo.__file__))
    assert report["metrics"] == h.digest(Path(det.__file__))
    assert report["scenes"] == h.digest(Path(scenes.__file__))
    assert h.digest(path) == report["checkpoint"]
    assert det.detection_pass(report["yolo"]["normal"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = yolo.GridYOLO()
    net.load_state_dict(saved["weights"])
    assert saved["cuts"] == report["cutoffs"]
    return net.eval(), saved["cuts"], report["checkpoint"]


def chroma(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    keep = (r>95) & (r>1.34*g) & (g>1.16*b) & (r-b>65) & (r>1.65*b)
    if not keep.any():
        return None
    return np.percentile(np.column_stack((g[keep]/r[keep], b[keep]/r[keep])), [10, 50, 90], axis=0).ravel()


def calibrate(train, rows):
    # The two reference colors are estimated from Train only.
    refs = []
    for kind in ("single", "similar"):
        data = [chroma(img) for img, row in zip(train, rows, strict=True) if row["kind"] == kind]
        refs.append(np.median([v for v in data if v is not None], axis=0))
    return np.stack(refs)


def position(box, cls):
    # Boundary coordinates -> pixel indices -> top optical ray, XY in base.
    uv = (box[:2]+box[2:4])/2 - .5
    z = h.obj.HEIGHT if cls == 1 else h.Z+.014
    xy = h.project(uv, z)
    return np.r_[xy, z if cls == 1 else h.Z]


def features(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    keep = (r>95) & (r>1.34*g) & (g>1.16*b) & (r-b>65) & (r>1.65*b)
    if not np.any(keep):
        return np.zeros(26)
    r, g, b = r[keep], g[keep], b[keep]
    # Local color spread, hue, saturation and area, no absolute image coordinates.
    values = np.column_stack((g/r, b/r, (g-b)/(r-b), (r-b)/r, g/b))
    return np.r_[len(r), np.percentile(values, [0, 10, 50, 90, 100], axis=0).ravel()]


def fit_guard(train, rows):
    samples = [(features(img), int(row["kind"] != "similar"))
               for img, row in zip(train, rows, strict=True)
               if row["kind"] in ("single", "pair", "novel", "similar")]
    x, y = zip(*samples)
    return ExtraTreesClassifier(n_estimators=96, class_weight="balanced", max_depth=7,
                                n_jobs=1, random_state=91517).fit(x, y)


def permission(rgb, proposals, cuts, refs, need_bin):
    """No seed, scene, MuJoCo handles, ID mask or ground truth available here."""
    cubes, bins = [proposals[(proposals[:, 5] == c) & (proposals[:, 4] >= t)]
                   for c, t in enumerate(cuts)]
    if not len(cubes) or len(bins) != int(need_bin):
        return None, "count"
    n, center, ambiguous = h.center(rgb)
    if ambiguous or not 7 <= n <= 22:
        return None, "visibility"
    if isinstance(refs, np.ndarray):
        distances = np.linalg.norm(refs-chroma(rgb), axis=1)
        accept = distances[0] < distances[1]
    else:
        accept = refs.predict_proba(features(rgb)[None])[0, 1] >= .65
    if not accept:
        return None, "color"
    # Keep only one spatial cluster. Always use the YOLO center for motion.
    uv = (cubes[:, :2]+cubes[:, 2:4])/2 - .5
    if np.any(np.linalg.norm(uv-center, axis=1) > 3):
        return None, "disagreement"
    box = cubes[cubes[:, 4].argmax()]
    if abs(box[0]+box[2]-128) < 14 or min(box[2:4]-box[:2]) < 2.5:
        return None, "occlusion"
    xyz = position(box, 0)
    if not (.145 < np.linalg.norm(xyz[:2]) < .305 and xyz[0] > .04):
        return None, "workspace"
    dest = position(bins[0], 1) if need_bin else None
    if need_bin and np.linalg.norm(xyz[:2]-dest[:2]) < .14:
        return None, "clearance"
    return (xyz, dest), "allow"


def audit(rows):
    # Test both requested jobs on every frame. A prediction never gets the true kind.
    ok = True
    counts = {}
    for kind in (*NORMAL, *HARD):
        group = [r for r in rows if r["kind"] == kind]
        assert len(group) == 30
        accepted = [sum(r[job] == "allow" for r in group) for job in ("solo", "paired")]
        counts[kind] = accepted
        if kind in NORMAL:
            correct = int(kind != "single")
            ok &= accepted[correct] >= 27 and accepted[1-correct] == 0
        else:
            ok &= sum(accepted) == 0
    p95 = []
    for col, limit in zip(("cube_mm", "bin_mm"), LIMITS):
        errors = [r[col] for r in rows if r["kind"] in NORMAL and col in r]
        q = float(np.percentile(errors, 95)) if errors else None
        p95.append(q)
        ok &= q is not None and q <= limit
    return dict(counts=counts, p95_mm=p95, gate=bool(ok))


def held_out(mj, m, d, opts, qa, ua, renderer, used, start_seed):
    m.geom("brick_shape").size[:] = .014
    m.geom("brick_shape").rgba[:] = m.geom("block_shape").rgba
    m.geom("can_shape").rgba[:] = [.91, .38, .13, 1.]
    cube = m.geom("block_shape").id
    def render(ids=False):
        return scenes.render(renderer, mj, d, opts, ids)
    for j, kind in enumerate(scenes.KINDS):
        start = start_seed+j*10000
        n = 0
        for seed in range(start, start+10000):
            scene = scenes.layout(kind, seed, np.random.default_rng(seed))
            if scene is None:
                continue
            scenes.reset(mj, m, d, qa, ua, scene)
            if kind == "multi":
                d.joint("brick_free").qpos[2] = h.Z
                mj.mj_forward(m, d)
            ids = render(True)
            visible = int((ids == cube).sum())
            if kind in (*NORMAL, "multi") and visible < 9:
                continue
            if kind == "multi" and (ids == m.geom("brick_shape").id).sum() < 9:
                continue
            if kind == "partial" and not 4 <= visible <= 8:
                continue
            if kind == "hidden" and visible:
                continue
            rgb = render()
            key = sha256(rgb).digest()
            if key in used:
                continue
            if kind in ("hidden", "partial"):
                d.qpos[qa[0]] = 2.5
                mj.mj_forward(m, d)
                if (render(True) == cube).sum() < visible+2:
                    continue
            used.add(key)
            yield seed, kind, rgb, scene, visible
            n += 1
            if n == 30:
                break
        assert n == 30


def main():
    net, cuts, checkpoint = model()
    train, labels = yolo.load("train")
    refs = calibrate(train, labels)
    start = perf_counter()
    guard = fit_guard(train, labels)
    fit_s = perf_counter()-start
    joblib.dump(guard, h.OUT/"guard.joblib")
    used = {sha256(img).digest() for img in train}
    for split in ("validation", "test"):
        used.update(sha256(img).digest() for img in yolo.load(split)[0])
    mj, m, d, opts, (qa, ua, *_) = scenes.setup()
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), layout="constrained")
    with mj.Renderer(m, height=h.HEIGHT, width=h.WIDTH) as renderer:
        for kind, start, count in scenes.LEGACY:
            for seed in range(start, start+count):
                scenes.reset(mj, m, d, qa, ua, h.sample(seed, kind))
                used.add(sha256(scenes.render(renderer, mj, d, opts)).digest())
        # Reserve the previous images by hash, without selecting on their predictions.
        for _ in held_out(mj, m, d, opts, qa, ua, renderer, used, 400000):
            pass
        stream = held_out(mj, m, d, opts, qa, ua, renderer, used, 500000)
        for seed, kind, rgb, truth, pixels in stream:
            start = perf_counter()
            p, = yolo.predict(net, rgb[None])
            single, a = permission(rgb, p, cuts, guard, False)
            pair, b = permission(rgb, p, cuts, guard, True)
            ms = 1000*(perf_counter()-start)
            _, prior_a = permission(rgb, p, cuts, refs, False)
            _, prior_b = permission(rgb, p, cuts, refs, True)
            row = dict(seed=seed, kind=kind, pixels=pixels, solo=a, paired=b, ms=ms,
                       v1_solo=prior_a, v1_paired=prior_b,
                       raw_solo=int(det.choose(p, cuts, False) is not None),
                       raw_paired=int(det.choose(p, cuts, True) is not None))
            # Truth and case are first used here for post-hoc scoring.
            expected = single if kind == "single" else pair
            if expected is not None and kind in NORMAL:
                xyz, dest = expected
                row["cube_mm"] = 1000*np.linalg.norm(xyz[:2]-truth["objects_xy"][1])
                if dest is not None:
                    row["bin_mm"] = 1000*np.linalg.norm(dest[:2]-truth["bin_xy"])
            if len(rows) % 30 == 0:
                ax = axes.flat[len(rows)//30]
                ax.imshow(rgb)
                for x, y, r, bot, score, c in p:
                    if score >= cuts[int(c)]:
                        ax.add_patch(Rectangle((x-.5, y-.5), r-x, bot-y, fill=False,
                                               edgecolor=["#dc1375", "#024ac6"][int(c)], lw=1.3))
                ax.set_title(f"{kind} {seed} / {a if kind == 'single' else b}", fontsize=10)
                ax.axis("off")
            rows.append(row)
    fig.savefig(h.OUT/"boxes.png", dpi=150)
    h.write("permission.csv", rows)
    result = audit(rows)
    result.update(source=h.digest(Path(__file__)), refs=refs.tolist(), checkpoint=checkpoint,
                  guard=h.digest(h.OUT/"guard.joblib"), train_s=fit_s, sklearn=sklearn.__version__,
                  cuts=cuts, mujoco=mj.__version__, sha256=h.digest(h.OUT/"permission.csv"))
    print(result, flush=True)
    (h.OUT/"localization.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
