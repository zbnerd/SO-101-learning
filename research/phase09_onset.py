"""Kaggle CPU. Matched 3-second BC ablations for the onset of controller saturation."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_policy as policy
from phase09_policy import INPUT, OUT, digest, models, replay, sim, obj, pick


def first(mask):
    found = np.flatnonzero(mask)
    return int(found[0]) if found.size else None


@torch.inference_mode()
def main():
    start = perf_counter()
    torch.set_num_threads(1)
    card, = INPUT.rglob("policy.json")
    layouts, = INPUT.rglob("pick.json")
    video, = INPUT.rglob("full_video.json")
    path, = INPUT.rglob("scene_check.json")
    assert digest(card)==policy.POLICY and digest(layouts)==policy.LAYOUTS
    assert digest(video)==models.DATA["video"] and digest(path)==replay.SCENE
    root = path.with_name("sim_assets")
    for f,sha in json.loads(path.read_text())["files"].items():
        assert digest(root/f)==sha
    mj,cal = sim.runtime(root)
    m = obj.build(mj,root,circular=True)
    qa,ua,lo,hi = sim.indices(mj,m)
    joints = [m.joint(n).id for n in sim.NAMES]
    original = m.jnt_range[joints].copy(),m.actuator_ctrlrange[ua].copy()
    benchmark = np.deg2rad([cal.USD_SIM_JOINT_LIMITS_DEG[n] for n in sim.NAMES])
    bounds = np.array([cal.lerobot_position_bounds(n) for n in sim.NAMES])
    weights = {"bc":policy.load("bc",json.loads(card.read_text()))}
    _,stats,info = weights["bc"]
    rows = video.with_name("rows.npz")
    assert digest(rows)==json.loads(video.read_text())["files"]["rows.npz"]
    with np.load(rows,allow_pickle=False) as f:
        scale = f["sd"][6:]
        center = f["mean"][6:]
        tr = f["train"]
        mag = abs(f["x"][tr,6:]).max(1)
        actions = replay.to_angles(cal,f["a"][tr])
    p99 = np.percentile(mag,99)
    m.vis.quality.offsamples = 1
    m.geom_rgba[np.isin(m.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    report = dict(source_sha256=digest(Path(__file__)),policy_sha256=digest(Path(policy.__file__)),
                  weights=info,history_p99=float(p99),history_max=float(mag.max()),frames=90,
                  axes=sim.NAMES,native=bounds.tolist(),sim_rad=np.c_[lo,hi].tolist(),
                  benchmark_rad=benchmark.tolist(),train_target_clipped=int(np.any(
                      (actions<lo)|(actions>hi),axis=1).sum()),episodes=[])
    with mj.Renderer(m,height=96,width=128) as renderer:
        for run in json.loads(layouts.read_text())["episodes"]:
            scene = run["scene"]
            for variant in ("baseline","benchmark","zero_motion","frozen_rgb"):
                m.jnt_range[joints],m.actuator_ctrlrange[ua] = ((benchmark,benchmark)
                    if variant=="benchmark" else original)
                _,_,lower,upper = sim.indices(mj,m)
                d = mj.MjData(m)
                pick.place(mj,m,d,scene,qa,ua)
                history = np.zeros((9,6),np.float32)
                traces,steps,images = [],[],None
                for i in range(report["frames"]):
                    previous = d.qpos[qa].copy()
                    history[1:] = history[:-1].copy()
                    history[0] = replay.from_angles(cal,previous)
                    if not i:
                        history[1:] = history[0]
                    z = np.abs(((history[0]-history[1:]).ravel()-center)/scale).max()
                    if variant!="frozen_rgb" or i==0:
                        images = policy.observe(mj,renderer,opts,d)
                    x = np.repeat(history[:1],9,axis=0) if variant=="zero_motion" else history
                    target = policy.predict("bc",weights,x,images,None,0.)
                    angles = replay.to_angles(cal,[target])[0]
                    applied = np.clip(angles,lower,upper)
                    d.ctrl[ua] = applied
                    native = (target<bounds[:,0])|(target>bounds[:,1])
                    clipped = abs(angles-applied)>1e-8
                    traces.append((z,native,clipped,target,angles,applied))
                    mj.mj_step(m,d,nstep=obj.SUBSTEPS)
                    mj.mj_forward(m,d)
                    assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
                    steps.append(np.rad2deg(d.qpos[qa]-previous))
                z,native,clipped,target,angles,applied = map(np.asarray,zip(*traces))
                a,b,c = first(z>p99),first(native.any(1)),first(clipped.any(1))
                example = None
                if c is not None:
                    j = int(np.flatnonzero(clipped[c])[0])
                    example = dict(joint=sim.NAMES[j],raw=float(target[c,j]),
                                   before_deg=float(np.rad2deg(angles[c,j])),
                                   after_deg=float(np.rad2deg(applied[c,j])))
                row = dict(seed=scene["seed"],variant=variant,first_history=a,first_native=b,first_limit=c,
                           example=example,over_p99=int((z>p99).sum()),over_max=int((z>mag.max()).sum()),
                           native=int(native.any(1).sum()),limited=int(clipped.any(1).sum()),
                           limit_per_axis=clipped.sum(0).tolist(),history_peak=float(z.max()),
                           arm_rms_step_deg=float(np.sqrt(np.mean(np.square(np.array(steps)[:,:5])))),
                           first_command=applied[0].tolist())
                report["episodes"].append(row)
                print(row,flush=True)
    report["seconds"] = perf_counter()-start
    (OUT/"onset.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
