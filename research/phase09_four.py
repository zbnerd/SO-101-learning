"""First, validate the unmodified four MuJoCo props and both container shapes."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import phase09_detection_scenes as scenes
import phase09_instances as ins
import phase09_hover as h

NAMES = (*h.obj.ITEMS, "round_bin", "square_bin")
MODES = ("rgb", "hsv", "depth")


def sense(mj, m, d, opts, renderer, camera="top", truth=False):
    def capture():
        renderer.update_scene(d, camera=camera, scene_option=opts)
        return renderer.render()
    rgb = capture()
    renderer.enable_depth_rendering()
    depth = capture()
    renderer.disable_depth_rendering()
    cam = ins.Camera(d.cam_xpos[m.camera(camera).id].copy(), d.cam_xmat[m.camera(camera).id].copy().reshape(3, 3),
                     float(m.cam_fovy[m.camera(camera).id]), depth.shape)
    if not truth:
        return rgb, depth, cam
    renderer.enable_segmentation_rendering()
    seg = capture()
    renderer.disable_segmentation_rendering()
    return rgb, depth, cam, np.where(seg[..., 1] == mj.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)


def generate(mj, opts, circular):
    root = next(h.INPUT.rglob("scene_check.json")).with_name("sim_assets")
    m = h.obj.build(mj, root, circular=circular)
    m.vis.quality.offsamples = 1
    d = mj.MjData(m)
    qa, ua, *_ = h.sim.indices(mj, m)
    with mj.Renderer(m, height=192, width=256) as renderer:
        scenes.reset(mj, m, d, qa, ua, h.sample(0, "empty"))
        ref, base, _ = sense(mj, m, d, opts, renderer)
        for k, count in enumerate((40, 12, 24)):
            for j in range(count):
                seed = 710000+k*1000+100*int(circular)+j
                rng = np.random.default_rng(seed)
                side = rng.choice([-1, 1])
                points = np.array([[.075, .13], [.22, .11], [.105, .27], [.28, .25]])
                points = (rng.permutation(points)+rng.uniform(-.012,.012,(4,2)))*[1, side]
                scene = dict(objects_xy=points, bin_xy=[rng.uniform(.09, .23), -side*rng.uniform(.175, .24)],
                             bin_yaw=rng.uniform(-.45, .45))
                scenes.reset(mj, m, d, qa, ua, scene)
                for name in h.obj.ITEMS:
                    angle = rng.uniform(0, np.pi)
                    d.joint(name+"_free").qpos[3:] = [np.cos(angle), 0, 0, np.sin(angle)]
                mj.mj_forward(m, d)
                rgb, depth, camera, ids = sense(mj, m, d, opts, renderer, truth=True)
                labels = []
                for cls, name in enumerate((*h.obj.ITEMS, "bin")):
                    mask = np.isin(ids, np.flatnonzero(m.geom_bodyid == m.body(name).id))
                    assert mask.any(), (seed, name)
                    labels.append(dict(cls=cls+int(name == "bin" and not circular), box=ins.bbox(mask)))
                yield k, dict(seed=seed, gt=labels), (rgb, depth, ref, base, camera)


def main():
    start = perf_counter()
    mj, _, _, opts, _ = scenes.setup()
    data = [[], [], []]
    for circular in [True, False]:
        for k, row, sensors in generate(mj, opts, circular):
            data[k].append((row, sensors))
    out = []
    report = dict(source=h.digest(Path(__file__)), features=h.digest(Path(ins.__file__)),
                  counts=list(map(len, data)), mujoco=mj.__version__, sklearn=sklearn.__version__, passed=[])
    for mode in MODES:
        fit = [sample for r, view in data[0]
               for sample in ins.training_rows(ins.extract(*view, mode), r["gt"])]
        model = ins.fit(fit)
        def measure(split):
            rows, preds = [], []
            for row, view in split:
                rows.append(row)
                preds.append(ins.classify(model, ins.extract(*view, mode)))
            return rows, preds
        t = ins.threshold(*measure(data[1]), NAMES)
        results = ins.evaluate(*measure(data[2]), NAMES, t)
        out.extend(dict(mode=mode, threshold=t, **r) for r in results)
        if all(min(r["precision"], r["recall"]) >= .85 for r in results):
            report["passed"].append(mode)
        print(mode, t, [r["f1"] for r in results], flush=True)
    report["seconds"] = perf_counter()-start
    h.write("pilot.csv", out)
    (h.OUT/"pilot.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
