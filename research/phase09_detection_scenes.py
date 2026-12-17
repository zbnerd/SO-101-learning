"""Independent visible boxes for simulation only. No segmentation in the controller."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import phase09_hover as h

KINDS = ("single", "pair", "absent", "partial", "hidden", "similar", "multi", "novel")
SPLITS = {"train": (100000, 80), "validation": (200000, 16), "test": (300000, 30)}
LEGACY = (("single", 6000, 30), ("empty", 7000, 10), ("bin", 7100, 10),
          ("other", 7200, 10), ("behind_arm", 8000, 15))


def setup():
    mj, *_ = h.replay.scene(False)
    root = next(h.INPUT.rglob("scene_check.json")).with_name("sim_assets")
    m = h.obj.build(mj, root, circular=True)
    m.vis.quality.offsamples = 1
    m.geom_rgba[np.isin(m.geom_group, [3, 4])] = [.14, .61, .65, 1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0, 1, 1)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.body("base").xpos, 0, atol=1e-8)
    np.testing.assert_allclose(d.body("base").xmat.reshape(3, 3), np.eye(3), atol=1e-8)
    return mj, m, d, opts, h.sim.indices(mj, m)


def reset(mj, m, d, qa, ua, scene):
    h.pick.place(mj, m, d, scene, qa, ua)
    for item, loc in zip(h.obj.ITEMS, scene["objects_xy"], strict=True):
        if loc[0] < -1:
            d.joint(item + "_free").qpos[2] = -5.
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.qpos[qa], h.HOME)


def render(renderer, mj, d, opts, ids=False):
    if ids:
        renderer.enable_segmentation_rendering()
    renderer.update_scene(d, camera="top", scene_option=opts)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    image = renderer.render()
    if ids:
        renderer.disable_segmentation_rendering()
        return np.where(image[..., 1] == mj.mjtObj.mjOBJ_GEOM, image[..., 0], -1)
    return image


def box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]


def layout(kind, seed, rng):
    scene = h.sample(seed, "single")
    slots = scene["objects_xy"]
    sign = np.sign(slots[1][1])
    if kind != "single":
        scene["bin_xy"] = [rng.uniform(.075, .235), -sign * rng.uniform(.15, .26)]
    if kind in ("hidden", "partial"):
        y = rng.uniform(.008, .058) if kind == "partial" else rng.uniform(0, .006)
        slots[1] = [rng.uniform(.16, .235), sign*y]
    if kind == "novel":
        # Unseen annulus in Test. No such placements during fitting or selection.
        if seed >= SPLITS["test"][0]:
            phi = rng.uniform(.45, 1.1)
            slots[1] = (rng.uniform(.26, .28)*np.array([np.cos(phi), sign*np.sin(phi)])).tolist()
    if kind == "multi":
        slots[3] = [rng.uniform(.045, .085), sign*rng.uniform(.115, .23)]
        if np.linalg.norm(np.subtract(slots[1], slots[3])) < .075:
            return None
    if kind in ("absent", "similar"):
        if kind == "similar":
            slots[2] = slots[1]
        slots[1] = [-3., -2.]
    return scene


def main():
    mj, m, d, opts, (qa, ua, *_) = setup()
    summary = dict(mujoco=mj.__version__, numpy=np.__version__, scene=h.replay.SCENE,
                   source=h.digest(Path(__file__)), hover=h.digest(Path(h.__file__)),
                   splits=SPLITS, labels={}, duplicates_rejected=0)
    used = set()
    with mj.Renderer(m, height=h.HEIGHT, width=h.WIDTH) as renderer:
        def frame(ids=False):
            return render(renderer, mj, d, opts, ids)
        for kind, start, count in LEGACY:
            for seed in range(start, start+count):
                reset(mj, m, d, qa, ua, h.sample(seed, kind))
                used.add(sha256(frame()).digest())
        # Second cube and orange cylinder are static render props only.
        m.geom("brick_shape").size[:] = .014
        m.geom("brick_shape").rgba[:] = m.geom("block_shape").rgba
        m.geom("can_shape").rgba[:] = [.91, .38, .13, 1.]
        bin_ids = np.flatnonzero(m.geom_bodyid == m.body("bin").id)
        cube_id = m.geom("block_shape").id
        for split, (start, count) in SPLITS.items():
            images, rows = [], []
            for j, kind in enumerate(KINDS):
                n = 0
                for seed in range(start+j*10000, start+(j+1)*10000):
                    rng = np.random.default_rng(seed)
                    scene = layout(kind, seed, rng)
                    if scene is None:
                        continue
                    reset(mj, m, d, qa, ua, scene)
                    if kind == "multi":
                        d.joint("brick_free").qpos[2] = h.Z
                        mj.mj_forward(m, d)
                    ids = frame(True)
                    visible = int((ids == cube_id).sum())
                    if kind == "hidden" and visible:
                        continue
                    if kind == "partial" and not 4 <= visible <= 8:
                        continue
                    if kind in ("single", "pair", "multi", "novel") and visible < 9:
                        continue
                    rgb = frame()
                    fingerprint = sha256(rgb).digest()
                    if fingerprint in used:
                        summary["duplicates_rejected"] += 1
                        continue
                    labels = []
                    for name, mask in (("block", ids == cube_id),
                                       ("brick", ids == m.geom("brick_shape").id),
                                       ("bin", np.isin(ids, bin_ids))):
                        if mask.any():
                            labels.append(dict(cls=int(name == "bin"), box=box(mask),
                                               xyz=d.body(name).xpos.tolist(), pixels=int(mask.sum())))
                    expected = 1 + int(kind in ("pair", "partial", "novel")) + 2*int(kind == "multi")
                    if len(labels) != expected:
                        continue
                    if kind in ("partial", "hidden"):
                        d.qpos[qa[0]] = 2.5
                        mj.mj_forward(m, d)
                        clear = int((frame(True) == cube_id).sum())
                        if clear < visible+2:
                            continue
                    else:
                        clear = None
                    used.add(fingerprint)
                    images.append(rgb)
                    rows.append(dict(seed=seed, kind=kind, gt=labels, clear_pixels=clear))
                    n += 1
                    if n == count:
                        break
                assert n == count, (split, kind, n)
                print(split, kind, n, flush=True)
            path = h.OUT / f"boxes_{split}.npz"
            np.savez_compressed(path, rgb=np.stack(images), annotations=json.dumps(rows))
            summary["labels"][split] = dict(images=len(rows), sha256=h.digest(path),
                boxes=[sum(t["cls"] == c for row in rows for t in row["gt"]) for c in range(2)])
    (h.OUT/"scenes.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
