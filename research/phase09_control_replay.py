"""Rebuild verified MuJoCo poses for the Phase 9c viewer, without policy weights."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from phase09_servo import resp, slew, sensors, sim, replay, pick, obj, digest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/"results"
PULSE = RES/"phase09-pulse-v1"
OUT = ROOT/"figures/phase09/control_replay"
AXES = sim.NAMES


def restore(cal,log,settings,home,lo,hi,caps):
    # Ten significant digits recover the network's float32 targets exactly.
    # Rounding the float64 ctrl instead can change the object collisions.
    native = np.column_stack([log[f"target_{j}"] for j in range(6)]).astype(np.float32)
    raw = replay.to_angles(cal,native)
    issued = np.clip(raw,lo,hi)
    if settings.get("slew"):
        prev,vel = home,np.zeros(6)
        for i,goal in enumerate(issued):
            issued[i] = slew(goal,prev,vel,*caps,lo,hi)
            vel,prev = (issued[i]-prev)*30,issued[i]
    delay = settings.get("delay",0)
    if delay:
        arm = 5 if settings.get("arm_only") else 6
        issued[delay:,:arm] = issued[:-delay,:arm].copy()
        issued[:delay,:arm] = home[:arm]
    reference = np.column_stack([log[f"ctrl_{j}"] for j in range(6)])
    np.testing.assert_allclose(issued,reference,atol=1e-8,rtol=0)
    return raw,issued


def reconstruct(m,scene,raw,ctrl,expected,distances,pad):
    qa,ua,lo,hi = sim.indices(mj,m)
    dof = m.jnt_dofadr[[m.joint(n).id for n in AXES]]
    ids = np.array([m.body(n).id for n in obj.ITEMS])
    fingers = [m.body(n).id for n in ("gripper","moving_jaw_so101_v1")]
    pads = [m.geom(n).id for n in ("left_pad","right_pad")]
    table,bin_id = m.geom("table").id,m.body("bin").id
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    poses,features,hits,touch,dist = [],[],[],[],[]
    for i in range(len(ctrl)+1):
        s = sensors(mj,m,d,ids,fingers,pads,table,bin_id)
        poses.append(d.qpos.copy())
        hits.append(s["hit"])
        touch.append(s["touch"])
        dist.append(s["distance"])
        features.append(np.r_[d.qvel[dof],d.qacc[dof],d.qfrc_actuator[dof],s["tcp"],s["distance"],
                              s["loads"],s["hit"],np.interp(d.qpos[qa[-1]],*pad)])
        if i<len(ctrl):
            d.ctrl[ua] = ctrl[i]
            mj.mj_step(m,d,nstep=obj.SUBSTEPS)
            mj.mj_forward(m,d)
    poses,dist = np.stack(poses),np.stack(dist)
    assert not np.any(d.warning.number) and np.isfinite(poses).all()
    qerr = float(abs(poses[:,qa]-expected).max())
    derr = None if distances is None else float(abs(dist[1:]-distances).max())
    assert qerr<1e-8,(scene["seed"],qerr)
    if distances is not None:
        np.testing.assert_allclose(dist[1:],distances,rtol=5.01e-10,atol=1e-10)
    scores = dict(steps=len(ctrl),nearest_frame=(dist[1:].argmin(0)+1).tolist(),
                  min_mm=(1000*dist[1:].min(0)).tolist(),touch_frames=(np.array(touch[1:])>0).sum(0).tolist(),
                  hand_contacts=dict(zip(("table","bin"),np.sum(hits[1:],0).tolist())),
                  limited=int(((raw<lo)|(raw>hi)).any(1).sum()),qerr=qerr,derr=derr)
    fields = [f"{prefix}_{n}" for prefix in ("dq_rad_s","ddq_rad_s2","torque_Nm") for n in AXES]
    fields += ["tcp_x_m","tcp_y_m","tcp_z_m",*[f"distance_{n}_m" for n in obj.ITEMS],
               "fixed_object_N","moving_object_N","touch_table","touch_bin","pad_gap_mm"]
    return poses,np.array(features),fields,scores


def build(folder,cal,root,variant,kind,scenes,records,caps,pad):
    long_run = isinstance(records,dict)
    config = records["settings"] if long_run else {}
    m = obj.build(mj,root,circular=True)
    if config:
        resp.configure(mj,m,cal,config)
    if "jaw_force_limit" in config:
        force = config["jaw_force_limit"]
        m.actuator_forcerange[m.actuator("gripper").id]=[-force,force]
        mj.mj_setConst(m,mj.MjData(m))
    qa,ua,lo,hi = sim.indices(mj,m)
    curves,logs,commands,summaries = [],[],[],[]
    for index,scene in enumerate(scenes):
        seed = scene["seed"]
        distances = None
        if long_run:
            entry=records["episodes"][index]
            assert entry["seed"]==seed
            src=(PULSE if variant=="J" else folder)/entry["file"]
            assert digest(src)==entry["sha256"]
            log=np.genfromtxt(src,delimiter=",",names=True)
            def stack(k,n):
                return np.column_stack([log[f"{k}_{j}"] for j in range(n)])
            home=stack("q",6)[0]
            raw,ctrl=restore(cal,log,config,home,lo,hi,caps)
            expected=np.vstack([home,stack("q_next",6)])
            distances=stack("distance",4)
        else:
            row, = [r for r in records if r["kind"]==kind and r["seed"]==seed]
            if "steps" in row:
                steps=row["steps"]
                raw,ctrl,q,move=(np.array([x[k] for x in steps]) for k in
                                 ("target_rad","applied_rad","q_rad","move_deg"))
                expected=np.vstack([q,q[-1]+np.deg2rad(move[-1])])
            else:
                r=row["trace"]
                raw,ctrl=np.array(r["raw"]),np.array(r["ctrl"])
                expected=np.vstack([r["q_rad"][0],r["q_next"]])
        curve,log,fields,score=reconstruct(m,scene,raw,ctrl,expected,distances,pad)
        if long_run:
            for key in ("touch_frames","hand_contacts","nearest_frame"):
                if key in entry:
                    assert score[key]==entry[key]
            assert score["limited"]==entry["clipped_frames"][1]
            score.update(grasp=entry["grasp"],placed=entry["placed"])
        curves.append(curve)
        logs.append(log)
        commands.append(np.column_stack([raw,ctrl]))
        summaries.append(dict(scene=scene,scores=score))
    meta=dict(kind=kind,condition=variant,fps=30,revision=sim.REV,mujoco=mj.__version__,
              geometry_sha256=digest(Path(obj.__file__)),episodes=summaries,items=obj.ITEMS)
    path=OUT/f"{kind}_{variant}.npz"
    np.savez_compressed(path,meta=json.dumps(meta,allow_nan=False),poses=curves,
                        sensors=logs,names=fields,commands=commands)
    print(path.name,len(ctrl),max(r["scores"]["qerr"] for r in summaries),flush=True)


def main(folder):
    assert mj.__version__=="3.3.7" and digest(folder/"lerobot_calibration.py")==sim.CAL
    import importlib.util
    spec=importlib.util.spec_from_file_location("lerobot_calibration",folder/"lerobot_calibration.py")
    cal=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=cal
    spec.loader.exec_module(cal)
    root=Path.home()/".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"/sim.REV
    scenes=[e["scene"] for e in json.loads((RES/"phase09-roll-bc-v1/bc.json").read_text())["episodes"]]
    report=json.loads((RES/"phase09-response-v1/response.json").read_text())
    caps=tuple(np.array(report[k]) for k in ("velocity_cap","accel_cap"))
    pad=np.loadtxt(folder/"pad.csv",delimiter=",",skiprows=1).T[:2]
    OUT.mkdir(exist_ok=True)
    for label in "FJBCDEG":
        source=PULSE/"J.json" if label=="J" else next(RES.glob(f"phase09-ablation-*-v1/{label}.json"))
        build(folder,cal,root,label,"bc",scenes,json.loads(source.read_text()),caps,pad)
    for key,field in (("pulse","scale"),("feedback","label")):
        rows=json.loads((PULSE/f"{key}.json").read_text())["runs"]
        for value in sorted(set(r[field] for r in rows)):
            label=f"pulse{int(value*100)}" if key=="pulse" else ("h8" if value=="A" else "zero")
            for kind in ("bc","diffusion","hybrid","act"):
                build(folder,cal,root,label,kind,scenes,[r for r in rows if r[field]==value],caps,pad)


if __name__=="__main__":
    main(Path(sys.argv[1]))
