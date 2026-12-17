"""Render an offline playback figure for the first validation trajectory on Kaggle CPU."""
import base64
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from phase09_limits import read, replay, sim, OUT, digest, BASE

W,H = 384,288
STRIDE = 3


def main():
    start = perf_counter()
    ref,q,a,tr,ep,fr = read()
    mj,cal,arm,qa,ua,lo,hi = replay.scene(False)
    use = np.flatnonzero(ep==np.unique(ep[~tr])[0])
    assert not tr[use].any() and np.array_equal(fr[use],np.arange(len(use)))
    real = replay.to_angles(cal,q[use])
    init = np.clip(real,lo,hi)
    ctrl = np.clip(replay.to_angles(cal,a[use]),lo,hi)
    pred = replay.follow(mj,arm,qa,ua,init,ctrl,4)
    score = replay.scores([pred-real[1:]])["rmse_deg"]
    assert abs(score-ref["parts"]["validation"]["scores"]["delay_4"]["by_episode"][0])<1e-5
    pred = np.vstack((init[0],pred))

    # Use the tabletop for visualization only. Hide the props absent in free-space replay.
    root = next(replay.INPUT.rglob("scene_check.json")).with_name("sim_assets")
    m = sim.build(mj,root,True)
    m.vis.quality.offsamples = 1
    d = mj.MjData(m)
    addr = sim.indices(mj,m)[0]
    opt = mj.MjvOption()
    for name in (*sim.CUBES,"box"):
        m.geom_group[m.geom_bodyid==m.body(name).id] = 5
    opt.geomgroup[5] = 0
    opt.sitegroup[:] = 0
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,camera)
    camera.lookat[:] = [.15,0,.14]
    camera.distance = .83
    camera.azimuth = 133
    camera.elevation = -25
    frames = []
    samples = list(range(0,len(use),STRIDE))
    if samples[-1]!=len(use)-1:
        samples.append(len(use)-1)
    print("Playback frames",len(samples),flush=True)
    with mj.Renderer(m,height=H,width=W) as renderer:
        def view(cam):
            renderer.update_scene(d,camera=cam,scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            return renderer.render().copy()
        for i,t in enumerate(samples):
            d.qpos[addr] = real[t]
            mj.mj_forward(m,d)
            observed = view(camera)
            d.qpos[addr] = pred[t]
            mj.mj_forward(m,d)
            pair = np.hstack((observed,view(camera)))
            other = np.hstack((view("top"),view("wrist_cam")))
            raster = np.vstack((pair,other))
            assert np.ptp(raster)>0
            stream = BytesIO()
            Image.fromarray(raster).save(stream,format="JPEG",quality=80)
            frames.append(base64.b64encode(stream.getvalue()).decode("ascii"))
            if i%50==0:
                print(i,round(perf_counter()-start,1),flush=True)
    info = dict(trajectory_sha256=BASE,source_sha256=digest(Path(__file__)),frames=len(use),fps=sim.FPS,
                sample_stride=STRIDE,display_frames=len(samples),rmse=score,delay=4,seconds=perf_counter()-start)
    figure = dict(info=info,steps=samples,panels=frames,recorded=np.rad2deg(real).round(4).tolist(),
                  simulated=np.rad2deg(pred).round(4).tolist())
    (OUT/"playback.json").write_text(json.dumps(figure,separators=(",",":"),allow_nan=False))
    (OUT/"playback_metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    main()
