"""10.2. Independent appearance-only HOME comparison with bin-absent twins. No dispatch."""
from hashlib import sha256
import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from phase09_gates_probe import layout, rig, h, parallel, cam, bins, frame_truth
from phase09_pitch_roll import DATA, JOB, ledger
from phase10_loop_sensor import frozen, predict, destination, SIZE


def render(args, row, dr, present, net, base):
    t, r, _, _ = args
    seed = row["seed"]
    scene = layout(row)
    rng = np.random.default_rng(seed+301)
    m = t.m
    m.cam_fovy[t.top], m.light_dir[:], m.mat_rgba[:] = base
    # Keep HOME joints, all geometry, shape and yaw identical to the official trial.
    home = t.configure(seed, False)
    parts = scene.props(cam.scene.prop)
    noise, alpha = 0., 1.
    if dr:
        t.configure(seed, True)
        t.clear(home)
        t.mj.mj_forward(m, t.d)
        for obj in parts:
            obj.update(material=rng.choice(["cloth","gloss"]), color=int(rng.integers(7)))
        m.cam_fovy[t.top] *= float(rng.uniform(.91,1.09))
        rays = base[1] + rng.normal(0,.11,base[1].shape)
        m.light_dir[:] = rays/np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.e-6)
        noise = float(rng.uniform(1.,5.))
        alpha = float(rng.uniform(.28,.72))
    # Calibrate the independent, empty-workspace reference in the same view.
    bg = t.background
    bg.m.cam_quat[bg.top] = m.cam_quat[t.top]
    bg.m.cam_fovy[bg.top] = m.cam_fovy[t.top]
    t.place(parts if present else parts[:1])
    if dr and present:
        mats = np.unique(m.geom_matid[t.geoms[scene.shape]])
        assert np.all(mats >= 0)
        m.mat_rgba[mats,3] = alpha
    assert np.array_equal(t.d.qpos[t.qa], home)
    q = sha256(t.d.qpos.tobytes()).hexdigest()
    packet = t.snapshot(r, seed, 0)
    r.update_scene(t.d, camera="top", scene_option=t.opts)
    rgb = r.render().copy()
    if dr:
        rgb = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)
        rgb = np.clip(cv2.GaussianBlur(rgb, (3,3), .75)+rng.normal(0,noise,rgb.shape),0,255).astype(np.uint8)
    mask, rec = predict(net, rgb)
    b, status, guard, proposal = destination(bins, bins.destination, packet, mask, rec["detections"], .032)
    # Only score after both recognizers have returned.
    _, labels = frame_truth(t, r, scene)
    pixels, _, hidden = labels[scene.shape]
    truth = cv2.resize(pixels.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST).astype(bool)
    assert present or not pixels.any()
    iou = float((truth & mask).sum()/max(1, (truth | mask).sum()))
    assert t.d.time == 0.
    return dict(**row, **rec, dr=int(dr), present=int(present), shape=scene.shape,
                q=q, iou=iou, hit=int(iou>=.5), hidden=hidden, gt_px=int(truth.sum()), sigma=noise,
                alpha=alpha, fovy=m.cam_fovy[t.top], depth=guard, proposal=proposal, combined=status,
                issued=0, xyz_mm=1000*np.linalg.norm(np.r_[b.center-scene.dest[:2],b.height/2-.024])
                if b is not None and present else None)


def worker(i):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = frozen(DATA)
    rows = []
    with rig() as args:
        t = args[0]
        base = t.m.cam_fovy[t.top], t.m.light_dir.copy(), t.m.mat_rgba.copy()
        if not i:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB, weight=DATA["weight"],
                allocation=ledger.filehash(Path("allocation.json")), commands=0, torch=str(torch.__version__),
                mujoco=t.mj.__version__)))
        for part in DATA["jobs"].values():
            for item in part[i::3]:
                for dr in (False,True):
                    for present in (True,False):
                        rows.append(render(args,item,dr,present,net,base))
                print("PAIR", item["seed"], flush=True)
    return (rows,)


if __name__ == "__main__":
    import phase05_yolo_check as pin
    Path("/kaggle/temp/so101_yolo_cpu/Ultralytics").mkdir(exist_ok=True, parents=True)
    os.environ.update(YOLO_OFFLINE="True", YOLO_AUTOINSTALL="False", PIP_QUIET="1")
    pin.install(next(pin.ROOT.rglob(pin.WHEEL)))
    parallel(worker, ("visual",))
