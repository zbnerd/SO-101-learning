"""Phase 9c. Replay real commands on a free-standing SO-101 with 0 or 4 extra frames."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import phase09_mujoco as sim
from phase09_mujoco import NAMES, SUB, FPS, OUT, digest

INPUT = Path("/kaggle/input")
SCENE = "a5f025bfeeb5cd52f951fb9ac2928105f5fab8922d3c1b1c00e9ffdf5ffe5231"
VIDEO = "b966a2d04c2b51f7f6090f9ed7ec08d6803d8bc1050597099b4f7db92ac3393f"
SPLIT = "f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd"


def scene(table):
    path, = INPUT.rglob("scene_check.json")
    assert digest(path)==SCENE
    audit = json.loads(path.read_text())
    assert audit["source_sha256"]==digest(Path(sim.__file__))
    root = path.with_name("sim_assets")
    for f,h in audit["files"].items():
        assert digest(root/f)==h,f
    mj,cal = sim.runtime(root)
    m = sim.build(mj,root,table)
    qa,ua,lo,hi = sim.indices(mj,m)
    assert np.array_equal(lo,audit["lower"]) and np.array_equal(hi,audit["upper"])
    return mj,cal,m,qa,ua,lo,hi


def to_angles(cal,raw):
    # Use the benchmark's separate gripper mapping. The Menagerie bounds apply later.
    return np.array([[cal.lerobot_position_to_sim_radians(n,float(v)) for n,v in zip(NAMES,row,strict=True)]
                     for row in raw])


def from_angles(cal,rad):
    return np.array([cal.sim_degrees_to_lerobot_position(n,float(v))
                     for n,v in zip(NAMES,np.rad2deg(rad),strict=True)])


def bounds(cal,raw,rad,lo,hi):
    ranges = np.array([cal.lerobot_position_bounds(n) for n in NAMES]).T
    excess = np.abs(rad-np.clip(rad,lo,hi))
    ticks = np.array([[cal.lerobot_position_to_motor_position(n,float(v)) for n,v in zip(NAMES,row,strict=True)]
                      for row in raw])
    return dict(raw_min=raw.min(0).tolist(),raw_max=raw.max(0).tolist(),
                outside_native=((raw<ranges[0])|(raw>ranges[1])).sum(0).tolist(),
                fraction_within_001_tick=(np.abs(ticks-np.rint(ticks))<.01).mean(0).tolist(),
                mj_excess_count=(excess>1e-8).sum(0).tolist(),
                rows_clipped=int(np.any(excess>1e-8,axis=1).sum()),
                max_excess_deg=np.rad2deg(excess.max(0)).tolist())


def follow(mj,m,qa,ua,q,u,delay):
    d = mj.MjData(m)
    d.qpos[qa] = d.ctrl[ua] = q[0]
    mj.mj_forward(m,d)
    pred = np.empty_like(q[1:])
    for t in range(len(pred)):
        d.ctrl[ua] = u[t-delay] if t>=delay else q[0]
        mj.mj_step(m,d,nstep=SUB)
        pred[t] = d.qpos[qa]
    assert np.isfinite(pred).all() and not np.any(d.warning.number)
    assert abs(d.time-len(pred)/FPS)<1e-7
    return pred


def scores(errors):
    e = np.rad2deg(np.vstack(errors))
    sq = e**2
    return dict(rmse_deg=float(np.sqrt(sq.mean())),mae_deg=float(np.mean(abs(e))),
                arm_rmse_deg=float(np.sqrt(sq[:,:5].mean())),
                joint_rmse_deg=np.sqrt(sq.mean(0)).tolist(),
                p95_abs_deg=np.percentile(abs(e),95,axis=0).tolist(),
                by_episode=[float(np.sqrt(np.mean(np.rad2deg(x)**2))) for x in errors])


def main():
    start = perf_counter()
    mj,cal,m,qa,ua,lo,hi = scene(False)
    path, = INPUT.rglob("full_video.json")
    assert digest(path)==VIDEO
    report = json.loads(path.read_text())
    assert report["split_sha256"]==SPLIT and report["fps"]==FPS
    info, = INPUT.rglob("meta/info.json")
    assert digest(info)==report["inputs"]["meta/info.json"]
    features = json.loads(info.read_text())["features"]
    for key in ("observation.state","action"):
        assert features[key]["names"]==cal.LEROBOT_JOINT_FEATURE_ORDER
    data = path.with_name("rows.npz")
    assert digest(data)==report["files"]["rows.npz"]
    with np.load(data,allow_pickle=False) as z:
        q,u,tr,ep,fr = (z[key] for key in ("q","a","train","ep","frame"))
    assert q.shape==u.shape==(26271,6) and tr.sum()==23289
    assert set(ep[tr]).isdisjoint(ep[~tr])
    assert np.isfinite(q).all() and np.isfinite(u).all()
    rad,cmd = to_angles(cal,q),to_angles(cal,u)
    parts = {}
    fig,axes = plt.subplots(3,2,figsize=(13,8),layout="constrained",sharex=True)
    for part,mask in (("train",tr),("validation",~tr)):
        keys = np.unique(ep[mask])
        assert len(keys)==report["counts"][part]["episodes"]
        errors = {name:[] for name in ("hold_observed","delay_0","delay_4")}
        for j,key in enumerate(keys):
            use = np.flatnonzero(ep==key)
            assert np.all(mask[use]) and np.array_equal(fr[use],np.arange(len(use)))
            target = rad[use]
            init = np.clip(target,lo,hi)
            ctrl = np.clip(cmd[use],lo,hi)
            predictions = {"hold_observed":target[:-1]}
            for delay in (0,4):
                predictions[f"delay_{delay}"] = follow(mj,m,qa,ua,init,ctrl,delay)
            for k,val in predictions.items():
                errors[k].append(val-target[1:])
            if part=="validation" and j==0:
                seconds = np.arange(1,len(use))/FPS
                for k,ax in enumerate(axes.flat):
                    ax.plot(seconds,np.rad2deg(target[1:,k]),label="Observed",color="#171f36")
                    for name in ("delay_0","delay_4"):
                        ax.plot(seconds,np.rad2deg(predictions[name][:,k]),lw=1,alpha=.85,label=name)
                    ax.set_title(NAMES[k])
                axes[0,0].legend()
        paired = sum(map(len,errors["delay_0"]))
        assert paired==mask.sum()-len(keys)
        parts[part] = dict(episodes=len(keys),frames=int(mask.sum()),pairs=paired,
                           state=bounds(cal,q[mask],rad[mask],lo,hi),action=bounds(cal,u[mask],cmd[mask],lo,hi),
                           scores={k:scores(e) for k,e in errors.items()})
        print(part,paired,{k:s["rmse_deg"] for k,s in parts[part]["scores"].items()},flush=True)
    fig.supxlabel("Time in demonstration (s)")
    fig.supylabel("Benchmark joint angle (degrees)")
    fig.savefig(OUT/"trajectory.png",dpi=135)
    plt.close(fig)
    output = dict(source_sha256=digest(Path(__file__)),scene_sha256=SCENE,video_sha256=VIDEO,
                  split_sha256=SPLIT,names=NAMES,fps=FPS,substeps=SUB,mujoco=mj.__version__,
                  numpy=np.__version__,parts=parts,seconds=perf_counter()-start)
    (OUT/"trajectory.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
