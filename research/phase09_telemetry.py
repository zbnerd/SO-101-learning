"""Kaggle CPU. Recover synchronized observations by integrating archived commands.
Regenerated policy predictions are logged but never feed the actuators.
"""
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

import phase09_policy as live
from phase09_policy import INPUT, OUT, obj, pick, sim, models, replay, digest

WHEELS = "5b10daed3ab6dd78e856b27008b11e22ad8611ac20be005d1f0b679324b88e18"
RUNS = dict(bc="b096660ca95f2d23be6119b254e606ce8bd5254add5551b8d0e88060a2371b54",
            act="551ede54bc3a6178c190d4c67ed2c2861335d48e3f3c497c03e45474a04c39ce",
            diffusion="d0eb9415820c6793ccdfa8aff1834c59be387bb069c43ae191c921997275f277",
            hybrid="2ab7946dc8f54c254b3f9b3ef1074954abcdf8879f8574d168dfa8ab31378bc4")
N = live.STEPS
NAMES = sim.NAMES


def install():
    manifest, = INPUT.rglob("bag_wheels.json")
    assert digest(manifest)==WHEELS
    root = manifest.with_name("bag_wheels")
    wheels = []
    for f,sha in json.loads(manifest.read_text()).items():
        assert digest(root/f)==sha
        wheels.append(str(root/f))
    dest = Path("/kaggle/temp/so101_ros")
    subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","--no-index",
                    "--target",str(dest),*wheels],check=True)
    sys.path.insert(0,str(dest))
    import phase09_rosbag as ros
    return ros


def infer(weights,history,images,noise,alpha,bag):
    q = history[0]
    raw = torch.from_numpy(np.concatenate([q,(q-history[1:]).reshape(-1)]))[None]
    rgb = torch.from_numpy(images)[None].permute(0,1,4,2,3).float()/255
    delta = {}
    for kind,(net,stats,_) in weights.items():
        x = (raw-stats["mean"])/stats["sd"]
        im = (rgb-stats["rgb_mean"])/stats["rgb_sd"]
        if kind=="bc":
            out = net(x,im)
        elif kind=="act":
            out = net(x,im)[0]
        else:
            out = net.sample(x,im,noise,models.STEPS)
        bag.vector(f"policy/{kind}/raw",out.numpy(),"time_major_then_joint")
        z = out if kind=="bc" else out[:,0]
        if kind=="diffusion":
            z = z*stats["diff_sd"]+stats["diff_mean"]
        delta[kind] = z*stats["action_sd"]
        bag.vector(f"policy/{kind}/residual",delta[kind].numpy())
    if len(delta)==2:
        residual = (1-alpha)*delta["bc"]+alpha*delta["diffusion"]
    else:
        residual = next(iter(delta.values()))
    return q+residual[0].numpy()


def contacts(mj,m,d,fingers,objects):
    loads = np.zeros(2)
    records = []
    wrench = np.zeros(6)
    for j,contact in enumerate(d.contact):
        a,b = map(int,contact.geom)
        ia,ib = int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
        mj.mj_contactForce(m,d,j,wrench)
        for hand,other in ((ia,ib),(ib,ia)):
            if hand in fingers and other in objects:
                loads[fingers.index(hand)] += max(float(wrench[0]),0.)
        records.append(dict(geom=[a,b],body=[m.body(ia).name,m.body(ib).name],
                            xyz_m=contact.pos.tolist(),basis_world=contact.frame.tolist(),
                            wrench_local=wrench.tolist()))
    return records,loads


def record(ros,mj,cal,m,renderer,opts,run,episode,ctrl,original,weights):
    import cv2
    kind,scene = run["kind"],episode["scene"]
    seed = scene["seed"]
    name = f"{kind}_seed_{seed}"
    folder = Path("/kaggle/temp")/name
    qa,ua,lo,hi = sim.indices(mj,m)
    dof = m.jnt_dofadr[[m.joint(n).id for n in NAMES]]
    bounds = np.array([cal.lerobot_position_bounds(n) for n in NAMES]).T
    fingers = [m.body(k).id for k in ("gripper","moving_jaw_so101_v1")]
    pads = [m.geom(k).id for k in ("left_pad","right_pad")]
    ids = [m.body(n).id for n in obj.ITEMS]
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    noise = torch.randn(N,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    history = np.zeros((9,6),np.float32)
    assert hashlib.sha256(ctrl.tobytes()).hexdigest()==episode["scores"]["commands_sha256"]
    jac = np.zeros((6,m.nv))
    state = np.zeros(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION))
    trace,clips,pred_gaps = [],[],[]
    worst = 0.
    meta = dict(seed=seed,model=kind,scene=scene,weights=run["weights"],alpha=run["alpha"],
                noise_seed=run["noise_seed"],fps=30,substeps=obj.SUBSTEPS,axes=NAMES,items=obj.ITEMS,
                reference_sha256=RUNS[kind],command_sha256=episode["scores"]["commands_sha256"],
                mujoco=mj.__version__,revision=sim.REV,origin_ns=ros.stamp(0),
                conventions="world SI, ROS xyzw, native LeRobot positions, policy outputs recomputed",
                integration="MuJoCo mjSTATE_INTEGRATION before applying archived command",
                sensors="0..1440, control and images 0..1439")
    with ros.Recorder(folder,NAMES) as bag:
        for t in range(N+1):
            assert abs(d.time-t/30)<1.e-7 and not np.any(d.warning.number)
            worst = max(worst,float(abs(d.qpos-original[t]).max()))
            bag.tick(t)
            if t==0:
                bag.text("run",meta)
                bag.pose("bin",d.body("bin").xpos,d.body("bin").xquat)
            mj.mj_getState(m,d,state,mj.mjtState.mjSTATE_INTEGRATION)
            bag.vector("mujoco/integration",state,"mjSTATE_INTEGRATION")
            bag.joints("joint_states",d.qpos[qa],d.qvel[dof],d.qfrc_actuator[dof])
            bag.vector("joint_acceleration",d.qacc[dof])
            bag.vector("actuator_force",d.actuator_force[ua])
            history[1:] = history[:-1].copy()
            history[0] = replay.from_angles(cal,d.qpos[qa])
            if t==0:
                history[1:] = history[0]
            bag.vector("native/state",history[0])
            center = d.geom_xpos[pads].mean(0)
            bag.pose("tcp",center,d.xquat[fingers[0]])
            for label,idx in zip(obj.ITEMS,ids,strict=True):
                mj.mj_jacBody(m,d,jac[:3],jac[3:],idx)
                bag.pose("objects/"+label,d.xpos[idx],d.xquat[idx],jac@d.qvel)
            distance = np.linalg.norm(d.xpos[ids]-center,axis=1)
            hits,loads = contacts(mj,m,d,fingers,ids)
            bag.text("contacts",dict(frame=t,stamp_ns=bag.ns,contacts=hits))
            bag.vector("gripper",np.r_[d.qpos[qa[-1]],loads],"jaw_rad,fixed_object_N,moving_object_N")
            bag.vector("distance",distance,",".join(obj.ITEMS))
            if t==N:
                break
            images = live.observe(mj,renderer,opts,d)
            for label,image in zip(("top","wrist"),images,strict=True):
                ok,png = cv2.imencode(".png",image[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
                assert ok
                if t in (0,N-1):
                    assert np.array_equal(cv2.imdecode(png,1)[:,:,::-1],image)
                bag.camera(label,png)
            desired = infer(weights,history,images,noise[t:t+1],run["alpha"],bag)
            bounded = np.clip(desired,*bounds)
            before = replay.to_angles(cal,[desired])[0]
            rebuilt = np.clip(before,lo,hi)
            masks = np.r_[desired!=bounded,before!=rebuilt]
            pred_gaps.append(float(np.max(abs(rebuilt-ctrl[t]))))
            clips.append(masks)
            bag.vector("native/target",desired)
            bag.vector("native/bounded",bounded)
            bag.vector("limit_mask",masks,"native6,sim6")
            bag.joints("targets/before_sim_limits",before)
            bag.joints("targets/applied",ctrl[t])
            trace.append(dict(q=d.qpos[qa],native=history[0].copy(),v=d.qvel[dof],a=d.qacc[dof],
                              target=desired,before=before,ctrl=ctrl[t],distance=distance,
                              loads=loads,tcp=center))
            d.ctrl[ua] = ctrl[t]
            mj.mj_step(m,d,nstep=obj.SUBSTEPS)
            mj.mj_forward(m,d)
            if t in (0,299,899):
                print(name,t+1,"pose",worst,"command",max(pred_gaps),flush=True)
    assert worst<=5.001e-7, (name,worst)
    counts = bag.verify()
    assert set(counts.values())=={1,N,N+1}
    assert counts["/so101_sim/targets/applied"]==N
    mcap, = folder.glob("*.mcap")
    archive = OUT/(name+".zip")
    with ZipFile(archive,"w") as z:
        for p in (mcap,folder/"metadata.yaml"):
            z.write(p,arcname=f"{kind}/seed_{seed}/"+p.name)
    trace = {k:np.stack([r[k] for r in trace]) for k in trace[0]}
    np.savez_compressed(OUT/(name+"_metrics.npz"),**trace)
    clips = np.array(clips).reshape(N,2,6)
    count = clips.any(2).sum(0).tolist()
    onset = []
    for mask in clips.any(2).T:
        rows = np.flatnonzero(mask)
        onset.append(int(rows[0]) if len(rows) else None)
    metrics = dict(seed=seed,archive=archive.name,size=archive.stat().st_size,
                   archive_sha256=models.vf.digest(archive),mcap_sha256=models.vf.digest(mcap),
                   pose_max_abs=worst,recomputed_max_rad=max(pred_gaps),
                   mismatched_commands=int(np.sum(np.asarray(pred_gaps)>1e-6)),
                   clipped_frames=count,original_clipped=episode["scores"]["clipped_frames"],
                   first_clips=onset,by_joint=clips.sum(0).tolist(),
                   jaw_peak_N=trace["loads"].max(0).tolist(),counts=counts,
                   contact_frames=(trace["loads"]>0).sum(0).tolist())
    print(name,metrics["mismatched_commands"],count,flush=True)
    return metrics


@torch.inference_mode()
def main(kind):
    start = perf_counter()
    ros = install()
    torch.set_num_threads(1)
    path, = INPUT.rglob("scene_check.json")
    # The training run and the closed-loop replay both publish hybrid.json.
    report, = (p for p in INPUT.rglob(kind+".json") if digest(p)==RUNS[kind])
    card, = INPUT.rglob("policy.json")
    assert digest(path)==replay.SCENE and digest(card)==live.POLICY and digest(report)==RUNS[kind]
    run = json.loads(report.read_text())
    for module,key in [(obj,"geometry"),(pick,"pick"),(models,"models"),(live,"source")]:
        assert digest(Path(module.__file__))==run[key+"_sha256"]
    assert models.sources()==run["sources"]
    root = path.with_name("sim_assets")
    for f,sha in json.loads(path.read_text())["files"].items():
        assert digest(root/f)==sha
    mj,cal = sim.runtime(root)
    model = obj.build(mj,root,circular=True)
    model.vis.quality.offsamples = 1
    model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    policy = json.loads(card.read_text())
    weights = {key:live.load(key,policy) for key in run["weights"]}
    assert {k:v[2] for k,v in weights.items()}==run["weights"]
    commands = np.load(report.with_name(kind+"_commands.npy"),allow_pickle=False)
    with gzip.open(report.with_name(kind+"_plot.json.gz"),"rt") as stream:
        plot = json.load(stream)
    assert plot["results"]==run and commands.shape==(5,N,6)
    rows = []
    with mj.Renderer(model,height=96,width=128) as renderer:
        for args in zip(run["episodes"],commands,plot["curves"],strict=True):
            row,ctrl,poses = args
            rows.append(record(ros,mj,cal,model,renderer,opts,run,row,ctrl,np.array(poses),weights))
    data = dict(kind=kind,episodes=rows,reference_sha256=RUNS[kind],wheel_manifest=WHEELS,
                source_sha256=digest(Path(__file__)),writer_sha256=digest(Path(ros.__file__)),
                mujoco=mj.__version__,rosbags=version("rosbags"),numpy=np.__version__,
                torch=str(torch.__version__),seconds=perf_counter()-start)
    (OUT/f"{kind}_telemetry.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1])
