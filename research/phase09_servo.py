"""Kaggle CPU. Closed loop with the original BC and paired, isolated servo changes."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import phase09_policy as live
import phase09_response as resp
from phase09_policy import INPUT, OUT, obj, pick, sim, replay, digest, FPS, STEPS

RESPONSE = "d836e19fb9f1b7968ed5c3f3cb8081cb0e997839375596c3259a75b6644d4af7"
BASE = "b096660ca95f2d23be6119b254e606ce8bd5254add5551b8d0e88060a2371b54"
H99, HMAX = 5.205439567565918, 7.920942783355713  # Train, phase09-onset-v1


def slew(goal, prev, velocity, vmax, accel, lo, hi):
    """Limit command derivatives, including space to brake before the joint limit."""
    dv = accel / FPS
    def stop(dist):
        # k nonzero command intervals until rest at maximal braking.
        k = np.maximum(1, np.ceil((np.sqrt(1+8*FPS*np.maximum(0,dist)/dv)-1)/2))
        return FPS*dist/k + dv*(k-1)/2
    lower = np.maximum.reduce([-vmax, velocity-dv, -stop(prev-lo)])
    upper = np.minimum.reduce([vmax, velocity+dv, stop(hi-prev)])
    assert np.all(lower <= upper+1e-8)
    rate = np.clip(FPS*(goal-prev),lower,upper)
    return np.clip(prev+rate/FPS,lo,hi)


def sensors(mj,m,d,ids,fingers,pads,table,bin_id):
    touch = np.zeros((len(ids),2),bool)
    loads = np.zeros(2)
    positive = np.zeros((len(ids),2),bool)
    hit = np.zeros(2,bool)
    wrench = np.zeros(6)
    for i,(ga,gb) in enumerate(d.contact.geom):
        for a,b in ((ga,gb),(gb,ga)):
            body,other = m.geom_bodyid[[a,b]]
            if body in fingers:
                hit |= [b==table,other==bin_id]
                if other in ids:
                    j = fingers.index(body)
                    touch[ids==other,j] = True
                    mj.mj_contactForce(m,d,i,wrench)
                    loads[j] += max(0.,wrench[0])
                    positive[ids==other,j] |= wrench[0]>0
    tcp = d.geom_xpos[pads].mean(0)
    gap = 1000*mj.mj_geomDistance(m,d,*pads,1.,None)
    return dict(touch=touch.sum(1),loads=loads,hit=hit,tcp=tcp,gap_mm=gap,
                same_load=positive.all(1),distance_xy=np.linalg.norm(d.xpos[ids,:2]-tcp[:2],axis=1),
                distance=np.linalg.norm(d.xpos[ids]-tcp,axis=1),height=d.xpos[ids,2].copy())


def trial(mj,cal,m,renderer,opts,episode,weights,config,limits,label,steps=STEPS):
    scene = episode["scene"]
    seed = scene["seed"]
    qa,ua,lo,hi = sim.indices(mj,m)
    dof = m.jnt_dofadr[[m.joint(n).id for n in sim.NAMES]]
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    ids = np.array([m.body(n).id for n in obj.ITEMS])
    fingers = [m.body(n).id for n in ("gripper","moving_jaw_so101_v1")]
    pads = [m.geom(n).id for n in ("left_pad","right_pad")]
    table,bin_id = m.geom("table").id,m.body("bin").id
    bounds = np.array([cal.lerobot_position_bounds(n) for n in sim.NAMES]).T
    scale = weights["bc"][1]
    mean,sd = (scale[k].numpy().reshape(-1)[6:] for k in ("mean","sd"))
    history = np.zeros((9,6),np.float32)
    home = d.qpos[qa].copy()
    prev,vel = home,np.zeros(6)
    previous = d.xpos[ids].copy()
    delay = config.get("delay",0)
    trace = []
    if label=="A":
        # The archived BC rollout was closed loop. Verify the original controller
        # and reproduce every observed pose, without new inference for this arm.
        bag, = INPUT.rglob(f"bc_seed_{seed}_metrics.npz")
        with np.load(bag,allow_pickle=False) as f:
            logged = {k:f[k] for k in ("q","target","ctrl")}
        assert hashlib.sha256(logged["ctrl"].tobytes()).hexdigest()==episode["scores"]["commands_sha256"]
    for t in range(steps):
        tic = perf_counter()
        q = d.qpos[qa]
        history[1:] = history[:-1].copy()
        history[0] = replay.from_angles(cal,q)
        if not t:
            history[1:] = history[0]
        h = (history[0]-history[1:]).ravel()
        z = abs((h-mean)/sd).max()
        if label=="A":
            assert np.allclose(logged["q"][t],q,rtol=0,atol=1e-9)
            desired = logged["target"][t]
            elapsed = 0.
        else:
            images = live.observe(mj,renderer,opts,d)
            policy_history = history
            if config.get("mask_arm_history"):
                # Suppress only the 8 x 5 arm displacements. Keep actual measurements for z.
                policy_history = history.copy()
                policy_history[1:,:5] = history[0,:5]
            desired = live.predict("bc",weights,policy_history,images,None,0.)
            elapsed = 1000*(perf_counter()-tic)
        before = replay.to_angles(cal,[desired])[0]
        goal = np.clip(before,lo,hi)
        issued = slew(goal,prev,vel,*limits,lo,hi) if config.get("slew") else goal
        vel,prev = FPS*(issued-prev),issued
        ctrl = (trace[t-delay]["issued"] if t>=delay else home) if delay else issued
        if config.get("arm_only"):
            # Preserve the current jaw command. Do not mutate a stored, delayed array.
            ctrl = np.r_[ctrl[:5],issued[5]]
        if label=="A":
            assert np.array_equal(ctrl,logged["ctrl"][t])
        d.ctrl[ua] = ctrl
        mj.mj_step(m,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        read = sensors(mj,m,d,ids,fingers,pads,table,bin_id)
        pos = d.xpos[ids]
        offset = live.CORNERS @ d.xmat[ids].reshape(4,3,3).transpose(0,2,1)
        xy = pos[:,None,:2]+offset[:,:,:2]-scene["bin_xy"]
        inside = np.linalg.norm(xy,axis=2).max(1)<=obj.BIN_RADIUS+.001
        inside &= (pos[:,2]>.003)&(pos[:,2]<obj.HEIGHT)
        settled = inside & (read["touch"]==0) & (np.linalg.norm(pos-previous,axis=1)*FPS<.04)
        previous = pos.copy()
        trace.append(dict(q=q,target=desired,before=before,goal=goal,issued=issued,ctrl=ctrl,
                          q_next=d.qpos[qa],v_next=d.qvel[dof],a_next=d.qacc[dof],
                          force_next=d.actuator_force[ua],z=z,rgb_policy_ms=elapsed,
                          settled=settled,**read))
        if t in (0,299,899):
            print(label,seed,t+1,z,flush=True)
    assert abs(d.time-steps/FPS)<1e-6
    r = {k:np.stack([x[k] for x in trace]) for k in trace[0]}
    row = measure(r,limits,bounds)
    if label=="A":
        for key in ("grasp","placed","touch_frames","clipped_frames","hand_contacts"):
            assert row[key]==episode["scores"][key],key
    if config.get("slew"):
        v = np.diff(np.vstack([home,r["issued"]]),axis=0)*FPS
        assert np.all(abs(v)<=limits[0]+1e-7)
        assert np.all(abs(np.diff(v,axis=0,prepend=np.zeros((1,6))))*FPS<=limits[1]+1e-7)
    out = OUT/f"{label}_seed_{seed}.csv.gz"
    r = {"t_s":np.arange(steps)/FPS,"next_s":np.arange(1,steps+1)/FPS,**r}
    fields = {k:v.reshape(steps,-1) for k,v in r.items()}
    columns = [k if v.shape[1]==1 else f"{k}_{i}" for k,v in fields.items() for i in range(v.shape[1])]
    np.savetxt(out,np.column_stack(list(fields.values())),fmt="%.10g",delimiter=",",
               comments="",header=",".join(columns))
    row.update(seed=seed,file=out.name,sha256=digest(out))
    return row,r


def measure(r,limits,bounds):
    touch,hit = r["touch"],r["hit"]
    lift = (r["height"]>obj.HALF[:,2]+.025)&(touch==2)
    grasp = (lift[2:] & lift[1:-1] & lift[:-2]).any(0)
    placed = r["settled"][-15:].all(0)
    clip = r["before"]!=r["goal"]
    outside = (r["target"]<bounds[0]) | (r["target"]>bounds[1])
    v = FPS*(r["q_next"]-r["q"])
    a = FPS*np.diff(v,axis=0)
    def rms(x):
        return float(np.sqrt(np.mean(x*x)))
    def count(x):
        return int(x.any(1).sum())
    err = r["ctrl"]-r["q_next"]
    return dict(grasp=grasp.tolist(),placed=placed.tolist(),success=bool((grasp&placed).all()),
                touch_frames=(touch>0).sum(0).tolist(),both_frames=(touch==2).sum(0).tolist(),
                hand_contacts=dict(table=int(hit[:,0].sum()),bin=int(hit[:,1].sum())),
                hit=count(hit),clipped_frames=[count(outside),count(clip)],per_axis=clip.sum(0).tolist(),
                limited=count(abs(r["goal"]-r["issued"])>1e-8),
                h99=int((r["z"]>H99).sum()),hmax=int((r["z"]>HMAX).sum()),
                speed_over=count(abs(v)>limits[0]),accel_over=count(abs(a)>limits[1]),
                speed_rad_s=resp.describe(v),accel_rad_s2=resp.describe(a),gap_mm=resp.describe(r["gap_mm"]),
                first90_arm_deg=rms(np.rad2deg(v[:90,:5])/FPS),
                arm_deg_step=rms(np.rad2deg(v[:,:5])/FPS),arm_accel=rms(a[:,:5]),
                ctrl_next_rmse_rad=rms(err),ctrl_next_per_axis_rad=np.sqrt((err**2).mean(0)).tolist(),
                raw_next_rmse_rad=rms(r["before"]-r["q_next"]),
                min_mm=(r["distance"].min(0)*1000).tolist(),
                rgb_policy_ms=np.percentile(r["rgb_policy_ms"],[50,95]).tolist())


def chart(label,r):
    fig,axes = plt.subplots(4,1,figsize=(11,8),layout="constrained")
    times = np.arange(STEPS)/FPS
    for name in ("before","ctrl","q_next"):
        axes[0].plot(times[:90]+(1/FPS if name=="q_next" else 0),
                     r[name][:90,2],label=name,lw=1.1)
    axes[0].set(ylabel="Elbow (rad)",title=f"{label}   |   BC seed 11   |   First 3 seconds")
    axes[0].legend(ncol=3)
    axes[1].plot(times,r["z"],lw=.8)
    axes[1].axhline(H99,color="red",ls="--",label="Train P99")
    axes[1].set(ylabel="H8 max |z|",title="Full 48 seconds")
    axes[1].legend()
    axes[2].plot(times+1/FPS,r["gap_mm"],lw=.8)
    axes[2].set(ylabel="Pad gap (mm)")
    axes[3].plot(times+1/FPS,1000*r["distance"],lw=.8)
    axes[3].set(ylabel="TCP to center (mm)",xlabel="Time (s)")
    axes[3].legend(obj.ITEMS,ncol=4)
    fig.savefig(OUT/f"{label}.png",dpi=130)
    plt.close(fig)


@torch.inference_mode()
def main(labels,combine,mask_arm=False):
    torch.set_num_threads(1)
    card, = INPUT.rglob("policy.json")
    base, = INPUT.rglob("bc.json")
    path, = INPUT.rglob("response.json")
    assert digest(card)==live.POLICY and digest(base)==BASE and digest(path)==RESPONSE
    archive = json.loads(base.read_text())
    assert archive["source_sha256"]==digest(Path(live.__file__))
    assert archive["geometry_sha256"]==digest(Path(obj.__file__))
    assert archive["pick_sha256"]==digest(Path(pick.__file__))
    assert archive["models_sha256"]==digest(Path(live.models.__file__))
    assert tuple(e["scene"]["seed"] for e in archive["episodes"])==pick.SEEDS
    report = json.loads(path.read_text())
    assert report["source"]==digest(Path(resp.__file__))
    limits = tuple(np.array(report[k]) for k in ("velocity_cap","accel_cap"))
    C,D = (report["settings"][report["selected"][k]] for k in ("mechanics","delay"))
    variants = dict(A={},B={"benchmark":True},C=C,D=D,E={"slew":True},
                    G={"delay":3,"arm_only":True})
    variants["J"] = {**C,**variants["G"],"jaw_force":2.}
    if "F" in labels:
        assert len(set(combine))>=2 and set(combine)<=set("BCDEG")
        assert not {"D","G"}.issubset(combine)
        variants["F"] = {k:v for name in combine for k,v in variants[name].items()}
    mj,cal,*_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    weights = {"bc":live.load("bc",json.loads(card.read_text()))}
    assert weights["bc"][2]==archive["weights"]["bc"]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    steps = 10*FPS if mask_arm else STEPS
    for label in labels:
        start = perf_counter()
        model = obj.build(mj,root,circular=True)
        model.vis.quality.offsamples = 1
        model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
        config = variants[label]
        if mask_arm:
            config = {**config,"mask_arm_history":True}
            label = "mask_"+label
        if any(k in config for k in (*resp.GAINS,"benchmark")):
            resp.configure(mj,model,cal,config)
        if "jaw_force" in config:
            model.actuator_forcerange[model.actuator("gripper").id] *= config["jaw_force"]
            mj.mj_setConst(model,mj.MjData(model))
        qa,ua,lo,hi = sim.indices(mj,model)
        data = dict(source=digest(Path(__file__)),baseline=BASE,response=RESPONSE,label=label,
                    settings=config,lower_rad=lo.tolist(),upper_rad=hi.tolist(),weights=archive["weights"],
                    mujoco=mj.__version__,torch=str(torch.__version__),numpy=np.__version__,
                    axes=sim.NAMES,items=obj.ITEMS,steps=steps,fps=FPS,substeps=obj.SUBSTEPS,episodes=[])
        with mj.Renderer(model,height=96,width=128) as renderer:
            for episode in archive["episodes"]:
                row,r = trial(mj,cal,model,renderer,opts,episode,weights,config,limits,label,steps)
                if mask_arm:
                    for key in ("grasp","placed","success"):
                        del row[key]
                    row["q_arm_rad"] = np.vstack([r["q"][0,:5],r["q_next"][:,:5]]).tolist()
                data["episodes"].append(row)
                if row["seed"]==11 and not mask_arm:
                    chart(label,r)
                print(label,row["seed"],row["clipped_frames"],row["h99"],row["arm_deg_step"],
                      row["hit"],row.get("grasp"),row.get("placed"),flush=True)
        data["seconds"] = perf_counter()-start
        (OUT/f"{label}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "",mask_arm="--mask-arm" in sys.argv[3:])
