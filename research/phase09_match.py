"""Kaggle CPU. Split the arm and jaw response and audit pad distances independently."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear

import phase09_response as resp
from phase09_response import replay, sim, obj, INPUT, OUT, digest, NAMES


def distances(mj,root):
    # The closest pair of points in two oriented boxes is a bounded least squares
    # problem in the two local 3-vectors. The separating plane checks optimality.
    m = obj.build(mj,root,circular=True)
    d = mj.MjData(m)
    a,b = [m.geom(n).id for n in ("left_pad","right_pad")]
    half = m.geom_size[[a,b]].ravel()
    grid = np.arange(-400,2201)*.001
    gaps,api = [],[]
    for x in grid:
        d.joint("gripper").qpos[0] = x
        mj.mj_fwdPosition(m,d)
        R,S = d.geom_xmat[[a,b]].reshape(2,3,3)
        matrix = np.c_[R,-S]
        shift = d.geom_xpos[b]-d.geom_xpos[a]
        fit = lsq_linear(matrix,shift,bounds=(-half,half),method="bvls",tol=1e-13)
        diff = shift-matrix@fit.x
        dist = np.linalg.norm(diff)
        lower = (diff@shift-abs(diff@matrix)@half)/max(dist,1e-12)
        assert fit.success and dist-max(0.,lower)<1e-8
        gaps.append(1000*dist)
        api.append(1000*mj.mj_geomDistance(m,d,a,b,1.,None))
    return grid,np.array(gaps),np.array(api)


def simulate(mj,cal,root,params,states,actions):
    m,(qa,ua,lo,hi) = resp.bare(mj,root,cal,params)
    g = ua[-1]
    m.actuator_gainprm[g,0] = 20*params.get("jaw_kp",1.)
    m.actuator_biasprm[g,1:3] = [-m.actuator_gainprm[g,0],-1.1*params.get("jaw_kv",1.)]
    m.actuator_forcerange[g] = np.array([-.6,.6])*params.get("jaw_force",1.)
    degrees = [cal.USD_SIM_JOINT_LIMITS_DEG[n] for n in NAMES]
    if params.get("joint_only"):
        m.jnt_range[[m.joint(n).id for n in NAMES]] = np.deg2rad(degrees)
    if params.get("ctrl_only"):
        m.actuator_ctrlrange[ua] = np.deg2rad(degrees)
    mj.mj_setConst(m,mj.MjData(m))
    _,_,lo,hi = sim.indices(mj,m)
    delay = params.get("arm_delay",0)
    poses,clips = [],0
    for y,u in zip(states,actions,strict=True):
        d = mj.MjData(m)
        pred = np.empty_like(y)
        pred[0] = d.qpos[qa] = d.ctrl[ua] = np.clip(y[0],lo,hi)
        mj.mj_forward(m,d)
        bounded = np.clip(u,lo,hi)
        clips += int((bounded[:-1]!=u[:-1]).any(1).sum())
        for t in range(len(y)-1):
            d.ctrl[ua[:5]] = (bounded[t-delay] if t>=delay else pred[0])[:5]
            d.ctrl[g] = bounded[t,5]
            mj.mj_step(m,d,nstep=obj.SUBSTEPS)
            pred[t+1] = d.qpos[qa]
        assert np.isfinite(pred).all() and not np.any(d.warning.number)
        poses.append(pred)
    return poses,clips


def main():
    start = perf_counter()
    mj,cal,*_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    meta, = INPUT.rglob("full_video.json")
    cache = meta.with_name("rows.npz")
    assert digest(meta)==replay.VIDEO and digest(cache)==json.loads(meta.read_text())["files"]["rows.npz"]
    with np.load(cache,allow_pickle=False) as f:
        q,a,tr,ep,fr = (f[k] for k in ("q","a","train","ep","frame"))
        sd = f["sd"][6:].reshape(8,6)
    idx = [np.flatnonzero(ep==key) for key in np.unique(ep[~tr])]
    assert len(idx)==5 and all(not tr[i].any() and np.array_equal(fr[i],np.arange(len(i))) for i in idx)
    target = [replay.to_angles(cal,q[i]) for i in idx]
    u = [replay.to_angles(cal,a[i]) for i in idx]
    ref = resp.motions(target,[q[i] for i in idx])
    grid,gap,api = distances(mj,root)
    report = dict(source=digest(Path(__file__)),response_source=digest(Path(resp.__file__)),scene=replay.SCENE,
                  video=replay.VIDEO,split=replay.SPLIT,mujoco=mj.__version__,numpy=np.__version__,axes=NAMES,
                  gap_disagreement_mm=float(abs(gap-np.maximum(api,0)).max()),
                  gap_disagreement_count=int((abs(gap-np.maximum(api,0))>.01).sum()),points=len(gap),
                  gap_examples={str(x):float(np.interp(x,grid,gap)) for x in (-.1,-.05,0.,.1,.48,1.,1.7)},
                  validation={})
    np.savetxt(OUT/"pad.csv",np.c_[grid,gap,api],header="rad,box_gap_mm,mj_signed_mm",comments="",delimiter=",")
    F = dict(kv=4,arm_delay=3)
    options = dict(real={},A={},joint_only=dict(joint_only=True),ctrl_only=dict(ctrl_only=True),
                   C=dict(kv=4),G2=dict(arm_delay=2),G=dict(arm_delay=3),F2=dict(kv=4,arm_delay=2),F=F,
                   jaw_kp=dict(**F,jaw_kp=2),jaw_kv=dict(**F,jaw_kv=.5),jaw_force=dict(**F,jaw_force=2))
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for name,params in options.items():
        poses,clips = (target,None) if name=="real" else simulate(mj,cal,root,params,target,u)
        z = ref if name=="real" else resp.motions(poses,[np.array([replay.from_angles(cal,v) for v in s]) for s in poses])
        scores = resp.summary(z,poses,u,(grid,gap),ref,sd)
        distances_by_axis = []
        for k,x,y in zip(resp.KEYS,z,ref,strict=True):
            denominator = sd if k=="history_native" else np.maximum(y.std(0),1e-6)
            distances_by_axis.append(np.mean(((x-y)/denominator).reshape(-1,6)**2,axis=0))
        sq = np.stack(distances_by_axis)
        arm = float(np.sqrt(sq[:,:5].mean(1)).mean())
        jaw = float(np.sqrt(sq[:,5]).mean())
        goal = np.concatenate([a[:-1]-y[:-1] for a,y in zip(u,poses,strict=True)])[:,:5]
        move = z[1][:,:5]/30
        scores.update(settings=params,arm_score=arm,jaw_score=jaw,clipped=clips,
                      goal_deg=float(np.rad2deg(np.mean(goal**2)**.5)),
                      motion_deg=float(np.rad2deg(np.mean(move**2)**.5)),
                      per_episode_position=[float(np.mean((s[1:]-y[1:])**2)**.5) for s,y in zip(poses,target)])
        report["validation"][name] = scores
        print(name,arm,jaw,scores["lag"]["best_rmse_frames"],flush=True)
        if name in ("real","A","G","F"):
            for i,axis in enumerate(axes[0]):
                axis.plot(np.arange(len(poses[0])-1)/30,30*np.diff(poses[0][:,2+i]),label=name,lw=1)
                axis.set(title=NAMES[2+i],ylabel="Speed (rad/s)",xlabel="Time (s)")
        if name in ("real","A","jaw_kv","jaw_kp","jaw_force"):
            axes[1,0].plot(np.arange(len(poses[0]))/30,np.interp(poses[0][:,5],grid,gap),label=name,lw=1)
        series = [np.c_[np.full(len(s),i),np.arange(len(s))/30,y,a,s] for i,(y,a,s) in enumerate(zip(target,u,poses))]
        np.savetxt(OUT/f"replay_{name}.csv.gz",np.vstack(series),delimiter=",",fmt="%.10g",comments="",
                   header="episode_order,t_s,"+",".join(f"{k}_{n}" for k in ("ref","action","observed") for n in NAMES))
    axes[0,0].legend()
    axes[1,0].set(title="Jaw kinematics",ylabel="Pad gap (mm)",xlabel="Time (s)")
    axes[1,0].legend(fontsize=8)
    axes[1,1].plot(grid,api,label="mj_geomDistance",lw=.9)
    axes[1,1].plot(grid,gap,label="Bounded least squares",lw=1.2)
    axes[1,1].set(title="Two pad surfaces",ylabel="Distance (mm)",xlabel="Jaw angle (rad)",xlim=(-.15,.52),ylim=(-6,45))
    axes[1,1].legend()
    fig.savefig(OUT/"match.png",dpi=135)
    report["seconds"]=perf_counter()-start
    (OUT/"match.json").write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
