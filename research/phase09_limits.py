"""Kaggle CPU. Vary only SO-101 travel limits. Count simulated self-contact and tracking error."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import phase09_trajectory as replay
from phase09_trajectory import INPUT, OUT, NAMES, SUB, digest, sim

BASE = "2b464bf88ca4729c6f3fb355c9363c3f35932656e22488f618b1bfde87d3999d"


def read():
    path, = INPUT.rglob("trajectory.json")
    assert digest(path)==BASE
    reference = json.loads(path.read_text())
    assert digest(Path(replay.__file__))==reference["source_sha256"]
    path, = INPUT.rglob("full_video.json")
    assert digest(path)==reference["video_sha256"]==replay.VIDEO
    rows = path.with_name("rows.npz")
    assert digest(rows)==json.loads(path.read_text())["files"]["rows.npz"]
    with np.load(rows,allow_pickle=False) as z:
        q,a,tr,ep,fr = (z[k] for k in ("q","a","train","ep","frame"))
    assert not set(ep[tr]).intersection(ep[~tr])
    return reference,q,a,tr,ep,fr


def main():
    start = perf_counter()
    reference,q,a,tr,ep,fr = read()
    mj,cal,m,qa,ua,lo,hi = replay.scene(False)
    assert m.nq==6 and m.nu==6
    target,u = replay.to_angles(cal,q),replay.to_angles(cal,a)
    joint = np.array([m.joint(n).id for n in NAMES])
    variants = {}
    for variant in ("original","benchmark"):
        if variant=="benchmark":
            limits = np.deg2rad([cal.USD_SIM_JOINT_LIMITS_DEG[n] for n in NAMES])
            m.jnt_range[joint] = limits
            m.actuator_ctrlrange[ua] = limits
            _,_,lo,hi = sim.indices(mj,m)
        result = {}
        for part,mask in (("train",tr),("validation",~tr)):
            errors = []
            contact_rows = reached = steps = clipped = 0
            depth = 0.
            for key in np.unique(ep[mask]):
                use = np.flatnonzero(ep==key)
                assert mask[use].all() and np.array_equal(fr[use],np.arange(len(use)))
                d = mj.MjData(m)
                y = target[use]
                ctrl = np.clip(u[use],lo,hi)
                clipped += int(np.any(abs(ctrl-u[use])>1.e-8,axis=1).sum())
                init = np.clip(y[0],lo,hi)
                d.qpos[qa] = d.ctrl[ua] = init
                mj.mj_forward(m,d)
                trajectory = np.empty_like(y[1:])
                for t in range(len(trajectory)):
                    d.ctrl[ua] = ctrl[t-4] if t>=4 else init
                    mj.mj_step(m,d,nstep=SUB)
                    trajectory[t] = d.qpos[qa]
                    if d.ncon:
                        contact_rows += 1
                        depth = max(depth,-float(d.contact.dist.min()))
                    reached += int(np.any((trajectory[t]<lo)|(trajectory[t]>hi)))
                steps += len(trajectory)
                assert not np.any(d.warning.number) and np.isfinite(trajectory).all()
                errors.append(trajectory-y[1:])
            scores = replay.scores(errors)
            if variant=="original":
                assert abs(scores["rmse_deg"]-reference["parts"][part]["scores"]["delay_4"]["rmse_deg"])<1e-5
            result[part] = dict(steps=steps,frames=int(mask.sum()),clipped_targets=clipped,
                                at_sample_with_contact=contact_rows,max_penetration_mm=depth*1000,
                                beyond_limits=reached,scores=scores)
            print(variant,part,steps,clipped,contact_rows,scores["rmse_deg"],flush=True)
        variants[variant] = dict(bounds_deg=np.rad2deg(np.c_[lo,hi]).tolist(),parts=result)
    result = dict(source_sha256=digest(Path(__file__)),base_sha256=BASE,mujoco=mj.__version__,
                  seconds=perf_counter()-start,delay=4,variants=variants)
    (OUT/"limits.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
