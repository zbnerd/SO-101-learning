"""Kaggle CPU. Replay real commands at 600 Hz and isolate one servo change at a time."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import phase09_objects as obj
import phase09_trajectory as replay
from phase09_trajectory import INPUT, OUT, sim, digest, NAMES

GAINS = {"kp":[.25,.5], "kv":[2.,4.], "damping":[2.,4.],
         "armature":[2.,4.], "forcerange":[.33,.67]}
OPTIONS = {"base":{}}
for param,values in GAINS.items():
    OPTIONS.update({f"{param}_{v:g}":{param:v} for v in values})
OPTIONS.update({"range":{"benchmark":True}, **{f"delay_{i}":{"delay":i} for i in (1,2,3,4,5,6)}})


def configure(mj,m,cal,settings):
    """Set absolute values relative to the stock arm; leave modified gripper servo fixed."""
    j = np.array([m.joint(n).id for n in NAMES])
    u = np.array([m.actuator(n).id for n in NAMES])
    a,d = u[:5],m.jnt_dofadr[j[:5]]
    kp,kv = 998.22*settings.get("kp",1.),2.731*settings.get("kv",1.)
    m.actuator_gainprm[a,0] = kp
    m.actuator_biasprm[a,1] = -kp
    m.actuator_biasprm[a,2] = -kv
    m.dof_damping[d] = .60*settings.get("damping",1.)
    m.dof_armature[d] = .028*settings.get("armature",1.)
    m.actuator_forcerange[a] = np.array([-2.94,2.94])*settings.get("forcerange",1.)
    if settings.get("benchmark"):
        bounds = np.deg2rad([cal.USD_SIM_JOINT_LIMITS_DEG[n] for n in NAMES])
        m.jnt_range[j] = bounds
        m.actuator_ctrlrange[u] = bounds
    mj.mj_setConst(m,mj.MjData(m))
    return sim.indices(mj,m)


def bare(mj,root,cal,settings):
    m = sim.build(mj,root,False)
    m.opt.timestep = 1/600
    m.opt.iterations = 35
    m.opt.impratio = 8
    g = m.actuator("gripper").id
    m.actuator_gainprm[g,0] = 20
    m.actuator_biasprm[g,1:3] = [-20,-1.1]
    m.actuator_forcerange[g] = [-.6,.6]
    m.actuator_ctrlrange[g] = [-.1,1.7]
    return m,configure(mj,m,cal,settings)


def jaw_table(mj,root):
    # Kinematic surface separation of the two simulator pads, not an encoder calibration.
    m = obj.build(mj,root,circular=True)
    d = mj.MjData(m)
    left,right = [m.geom(n).id for n in ("left_pad","right_pad")]
    grid = np.arange(-300,2151)*.001
    gap = []
    for angle in grid:
        d.joint("gripper").qpos[0] = angle
        mj.mj_fwdPosition(m,d)
        gap.append(1000*mj.mj_geomDistance(m,d,left,right,1.,None))
    return grid,np.array(gap)


def describe(x):
    return dict(mean=x.mean(0).tolist(),sd=x.std(0).tolist(),min=x.min(0).tolist(),max=x.max(0).tolist(),
                rms=np.sqrt(np.mean(x*x,axis=0)).tolist(),
                abs_p95=np.percentile(abs(x),95,axis=0).tolist(),
                abs_p99=np.percentile(abs(x),99,axis=0).tolist(),abs_max=abs(x).max(0).tolist())


def history(q):
    return np.stack([q-q[np.maximum(0,np.arange(len(q))-k)] for k in range(1,9)],axis=1)


def motions(seq,native):
    return [np.concatenate([s[1:] for s in seq]),
            np.concatenate([np.diff(s,axis=0)*30 for s in seq]),
            np.concatenate([np.diff(s,n=2,axis=0)*900 for s in seq]),
            np.concatenate([history(s)[1:] for s in native])]


def lag(seq,actions):
    # Every candidate uses exactly the same command anchors, strictly inside each episode.
    x = np.concatenate([s[:-11] for s in actions])
    dx = np.concatenate([np.diff(s,axis=0)[:-10] for s in actions])
    dx -= dx.mean(0)
    errors,corr = [],[]
    for shift in range(11):
        y = np.concatenate([s[shift:len(s)-11+shift] for s in seq])
        dy = np.concatenate([np.diff(s,axis=0)[shift:len(s)-11+shift] for s in seq])
        dy -= dy.mean(0)
        errors.append(np.sqrt(np.mean((x-y)**2,axis=0)))
        corr.append((dx*dy).sum(0)/np.maximum(1e-12,np.sqrt((dx**2).sum(0)*(dy**2).sum(0))))
    return dict(rmse_by_lag_rad=np.array(errors).tolist(),tracking_rmse_rad=errors[0].tolist(),
                best_rmse_frames=np.argmin(errors,axis=0).tolist(),
                delta_correlation=np.array(corr).tolist(),best_delta_frames=np.argmax(corr,axis=0).tolist())


KEYS = ("position_rad","speed_rad_s","acceleration_rad_s2","history_native")


def summary(motion,seq,u,pads,reference,sd):
    gap = np.interp(motion[0][:,-1],*pads)
    row = dict(lag=lag(seq,u),pad_gap_mm=describe(gap),gap_nonpositive=int((gap<=0).sum()))
    scaled = []
    for key,x,y in zip(KEYS,motion,reference,strict=True):
        row[key]=describe(x)
        row[key]["rmse"]=np.sqrt(np.mean((x-y)**2,axis=0)).tolist()
        row[key]["all_rmse"]=float(np.mean((x-y)**2)**.5)
        scale = sd if key=="history_native" else np.maximum(y.std(0),1e-6)
        scaled.append(float(np.mean(((x-y)/scale)**2)**.5))
    row.update(normalized=scaled,score=float(np.mean(scaled)))
    return row


def main():
    start = perf_counter()
    mj,cal,_,_,_,_,_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    path, = INPUT.rglob("full_video.json")
    assert digest(path)==replay.VIDEO
    data=json.loads(path.read_text())
    cache=path.with_name("rows.npz")
    assert digest(cache)==data["files"]["rows.npz"] and data["split_sha256"]==replay.SPLIT
    with np.load(cache,allow_pickle=False) as z:
        q,act,tr,ep,fr = (z[k] for k in ("q","a","train","ep","frame"))
        stats = (z["mean"][6:].reshape(8,6),z["sd"][6:].reshape(8,6))
    assert tr.sum()==23289 and (~tr).sum()==2982 and not set(ep[tr])&set(ep[~tr])
    angles,commands = replay.to_angles(cal,q),replay.to_angles(cal,act)
    pads=jaw_table(mj,root)
    grid=[-.10,-.05,0.,.05,.10,.20,.30,.48,1.,1.7]
    result=dict(source=digest(Path(__file__)),reference=replay.SCENE,video=replay.VIDEO,split=replay.SPLIT,
                axes=NAMES,mujoco=mj.__version__,numpy=np.__version__,settings=OPTIONS,
                jaw_rad=grid,pad_mm=np.interp(grid,*pads).tolist())
    traces={}
    for part,mask in (("validation",~tr),("train",tr)):
        ids=[np.flatnonzero(ep==key) for key in np.unique(ep[mask])]
        assert all(mask[idx].all() and np.array_equal(fr[idx],np.arange(len(idx))) for idx in ids)
        target=[angles[i] for i in ids]
        u=[commands[i] for i in ids]
        ref=motions(target,[q[i] for i in ids])
        report={"real":summary(ref,target,u,pads,ref,stats[1])}
        if part=="train":
            result["velocity_cap"]=np.percentile(abs(ref[1]),99,axis=0).tolist()
            result["accel_cap"]=np.percentile(abs(ref[2]),99,axis=0).tolist()
        else:
            traces["real"]=target[0]
        keys=list(OPTIONS) if part=="validation" else list(dict.fromkeys(["base",*result["selected"].values()]))
        for name in keys:
            config=OPTIONS[name]
            m,(qa,ua,lo,hi)=bare(mj,root,cal,config)
            delay=config.get("delay",0)
            seq=[]
            clip=contacts=0
            for y,c in zip(target,u,strict=True):
                d=mj.MjData(m)
                pred=np.empty_like(y)
                pred[0]=d.qpos[qa]=d.ctrl[ua]=np.clip(y[0],lo,hi)
                mj.mj_forward(m,d)
                applied=np.clip(c,lo,hi)
                clip+=int(np.any(c[:-1]!=applied[:-1],axis=1).sum())
                for t in range(len(y)-1):
                    d.ctrl[ua]=applied[t-delay] if t>=delay else pred[0]
                    mj.mj_step(m,d,nstep=obj.SUBSTEPS)
                    pred[t+1]=d.qpos[qa]
                    contacts+=int(d.ncon>0)
                assert np.isfinite(pred).all() and not np.any(d.warning.number)
                seq.append(pred)
            native=[np.array([replay.from_angles(cal,v) for v in s]) for s in seq]
            motion=motions(seq,native)
            row=summary(motion,seq,u,pads,ref,stats[1])
            row.update(clips=clip,contacts=contacts,transitions=len(motion[0]))
            report[name]=row
            print(part,name,row["normalized"],row["score"],perf_counter()-start,flush=True)
            if part=="validation":
                traces[name]=seq[0]
        result[part]=report
        if part=="validation":
            result["selected"]={k:min(candidates,key=lambda v:report[v]["score"]) for k,candidates in
                                (("mechanics",[n for n in keys if set(OPTIONS[n])&set(GAINS)]),
                                 ("delay",[n for n in keys if "delay" in OPTIONS[n]]))}
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for k in dict.fromkeys(["real","base",*result["selected"].values()]):
        for order,ax in enumerate(axes.flat[:3]):
            values=np.diff(traces[k][:,2],n=order)*30**order
            ax.plot(np.arange(order,len(traces[k]))/30,values,label=k,lw=1)
            ax.set(title=["Elbow position (rad)","Elbow velocity (rad/s)","Elbow acceleration (rad/s²)"][order],xlabel="Time (s)")
    axes[0,0].legend(fontsize=8)
    axes[1,1].plot(*pads)
    axes[1,1].axvline(0,c="gray",ls="--")
    axes[1,1].set(title="Signed pad surface distance",xlabel="Jaw angle (rad)",ylabel="mm")
    fig.savefig(OUT/"response.png",dpi=130)
    result["seconds"]=perf_counter()-start
    (OUT/"response.json").write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
