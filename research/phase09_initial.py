"""Phase 9c, Kaggle CPU. Factorial start-pose and H8 interventions on frozen video BC."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import phase09_policy as live
from phase09_policy import INPUT, OUT, digest, sim, replay, obj, pick, FPS

N = 90
PAIR = ("B", "E")
HISTORY = ("C", "C_pad", "C_zero")


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def check_start(mj,m,scene,qa,ua,pose):
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    d.qpos[qa] = d.ctrl[ua] = pose
    mj.mj_forward(m,d)
    assert np.all(d.qvel==0)
    return d


def starts(mj,m,cal,scenes,q,train,ep,fr):
    # Choose before inference. Use the same five eligible episodes for both frame
    # indices, paired with every layout. Do not project positions onto limits.
    qa,ua,lo,hi = sim.indices(mj,m)
    audit = Counter()
    pool = []
    order = [*np.unique(ep[~train]),*np.unique(ep[train])]
    assert len(order)==len(set(order))==39
    for key in order:
        ix = np.flatnonzero(ep==key)[:9]
        assert np.array_equal(fr[ix],np.arange(9)) and train[ix].all()==train[ix].any()
        split = "train" if train[ix[0]] else "validation"
        angles = replay.to_angles(cal,q[ix])
        ends = angles[[0,8]]
        mismatch = np.max(abs(np.array([replay.from_angles(cal,x) for x in ends])-q[ix[[0,8]]]))
        if np.any((ends<lo)|(ends>hi)) or mismatch>1e-4:
            audit[split+"_range"] += 1
        elif any(check_start(mj,m,s,qa,ua,x).ncon for s in scenes for x in ends):
            audit[split+"_initial_contact"] += 1
        else:
            audit[split+"_eligible"] += 1
            pool.append((split,int(key),ix,angles))
    return dict(audit),pool[:5]


def validation_cases(mj,m,cal,scenes,q,tr,ep,fr,mode):
    # The strict 0/8 eligibility check failed for every episode. Audit the two
    # endpoints separately. Keep the exact and projected first frames distinct.
    qa,ua,lo,hi = sim.indices(mj,m)
    cases,audit = [],[]
    for key in np.unique(ep[~tr]):
        ix = np.flatnonzero(ep==key)
        assert not tr[ix].any() and np.array_equal(fr[ix],np.arange(len(ix)))
        y = replay.to_angles(cal,q[ix])
        back = np.stack([replay.from_angles(cal,x) for x in y])
        outside = (y<lo)|(y>hi)
        loss = np.abs(back-q[ix])
        valid = ~outside.any(1) & (loss.max(1)<1e-4)
        info = dict(episode=int(key),outside=outside[[0,8]].tolist(),
                    excess_rad=(y-np.clip(y,lo,hi))[[0,8]].tolist(),
                    native_roundtrip_error=loss[[0,8]].tolist(),first_valid=None)
        audit.append(info)
        if mode=="poses":
            for name in PAIR:
                cases.append((name,y[0],None,"validation",int(key)))
                if outside[0].any():
                    cases.append((name+"_bound",np.clip(y[0],lo,hi),None,"validation",int(key)))
        else:
            for t in range(8,len(ix)):
                if valid[t-8:t+1].all() and not any(
                        check_start(mj,m,scene,qa,ua,y[t]).ncon for scene in scenes):
                    info["first_valid"]=t
                    history=q[ix[t-8:t+1][::-1]]
                    for name in HISTORY:
                        cases.append((name,y[t],history if name=="C" else None,"validation",int(key)))
                    break
    return audit,cases


def run(mj,m,cal,scene,renderer,opts,weights,stats,label,angles,past,kind="bc"):
    qa,ua,lo,hi = sim.indices(mj,m)
    bounds = np.array([cal.lerobot_position_bounds(n) for n in sim.NAMES]).T
    d = check_start(mj,m,scene,qa,ua,angles)
    initial_contacts = d.ncon
    history = np.array(past,dtype=np.float32,copy=True)
    assert history.shape==(9,6)
    assert np.max(abs(history[0]-replay.from_angles(cal,d.qpos[qa])))<1e-4
    trace = []
    noise = torch.randn(live.STEPS,8,6,generator=torch.Generator().manual_seed(live.models.NOISE))
    for t in range(N):
        q = d.qpos[qa]
        if t:
            history[1:] = history[:-1].copy()
        history[0] = replay.from_angles(cal,q)
        policy_input = np.repeat(history[:1],9,axis=0) if label in ("D","E","E_bound","C_zero") else history
        # Evaluate actual movement even if the policy sees no motion.
        h = (history[0]-history[1:]).ravel()
        z = abs((h-stats["center"])/stats["scale"]).max()
        images = live.observe(mj,renderer,opts,d)
        desired = live.predict(kind,weights,policy_input,images,noise[t:t+1],.2)
        raw = replay.to_angles(cal,[desired])[0]
        applied = np.clip(raw,lo,hi)
        d.ctrl[ua] = applied
        mj.mj_step(m,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        trace.append(dict(q=history[0].copy(),residual=desired-history[0],q_rad=q,raw=raw,ctrl=applied,
                          q_next=d.qpos[qa],z=z,contacts=d.ncon,
                          native=np.any((desired<bounds[0])|(desired>bounds[1]))))
    r = {k:np.stack([x[k] for x in trace]) for k in trace[0]}
    clip = (r["raw"]!=r["ctrl"]).any(1)
    wrist = r["q"][:,3]
    w = wrist<stats["val_min"][3]
    state_out = ((r["q"]<stats["train_min"])|(r["q"]>stats["train_max"])).any(1)
    high = r["z"]>stats["p99"]
    arm = np.rad2deg(r["q_next"][:,:5]-r["q_rad"][:,:5])
    row = dict(kind=kind,label=label,seed=scene["seed"],initial_contacts=int(initial_contacts),
               initial_q=r["q"][0].tolist(),wrist_at_100ms=float(wrist[3]),
               initial_residual=r["residual"][0].tolist(),first_wrist=first(w),wrist_low=int(w.sum()),
               first_clip=first(clip),first_native=first(r["native"]),first_h99=first(high),
               state_out=int(state_out.sum()),native=int(r["native"].sum()),clipped=int(clip.sum()),
               h99=int(high.sum()),hmax=int((r["z"]>stats["max"]).sum()),
               arm_deg_step=float(np.sqrt(np.mean(arm**2))),first10_deg=float(np.sqrt(np.mean(arm[:10]**2))))
    return row,r


def plot(examples,mode,p99,low):
    fig,axes = plt.subplots(3,1,figsize=(10,8),layout="constrained")
    t = np.arange(N)/FPS
    for label,r in examples.items():
        axes[0].plot(t[:15],r["q"][:15,3],".-",label=label)
        axes[1].plot(t,r["z"],lw=1)
        axes[2].plot(t,np.sqrt(np.mean(np.rad2deg(r["q_next"][:,:5]-r["q_rad"][:,:5])**2,axis=1)),lw=1)
    axes[0].axhline(low,color="black",ls=":",label="Validation min")
    axes[0].set(ylabel="Wrist flex (native)",title=f"BC  |  seed 11  |  {mode}  |  first available case")
    axes[0].legend(ncol=4,fontsize=8)
    axes[1].axhline(p99,color="red",ls="--",label="Train P99")
    axes[1].set(ylabel="H8 max |z| (observed)")
    axes[1].legend()
    axes[2].set(ylabel="Arm RMS (deg/step)",xlabel="Observation time (s)")
    fig.savefig(OUT/f"{mode}.png",dpi=135)
    plt.close(fig)


@torch.inference_mode()
def main(mode):
    start = perf_counter()
    assert mode in ("initial","poses","history","feedback")
    torch.set_num_threads(1)
    card, = INPUT.rglob("policy.json")
    layouts, = INPUT.rglob("pick.json")
    video, = INPUT.rglob("full_video.json")
    assert digest(card)==live.POLICY and digest(layouts)==live.LAYOUTS and digest(video)==replay.VIDEO
    meta = json.loads(video.read_text())
    rows = video.with_name("rows.npz")
    assert digest(rows)==meta["files"]["rows.npz"] and meta["split_sha256"]==replay.SPLIT
    mj,cal,*_ = replay.scene(False)
    m = obj.build(mj,next(INPUT.rglob("scene_check.json")).with_name("sim_assets"),circular=True)
    qa,ua,lo,hi = sim.indices(mj,m)
    m.vis.quality.offsamples = 1
    m.geom_rgba[np.isin(m.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    scenes = [row["scene"] for row in json.loads(layouts.read_text())["episodes"]]
    assert tuple(s["seed"] for s in scenes)==pick.SEEDS
    policy = json.loads(card.read_text())
    assert policy["selected_alpha"]==.2
    weights = {"bc":live.load("bc",policy)}
    with np.load(rows,allow_pickle=False) as f:
        q,a,tr,ep,fr = (f[k] for k in ("q","a","train","ep","frame"))
        assert tr.sum()==23289 and (~tr).sum()==2982
        mag = abs(f["x"][tr,6:]).max(1)
        stats = dict(center=f["mean"][6:],scale=f["sd"][6:],p99=np.percentile(mag,99),max=mag.max(),
                     train_min=q[tr].min(0),train_max=q[tr].max(0),val_min=q[~tr].min(0),
                     action_sd=a[tr].astype(float).std(0),residual_sd=(a[tr]-q[tr]).astype(float).std(0))
        for key in ("mean","sd","action_sd"):
            np.testing.assert_allclose(weights["bc"][1][key].numpy().reshape(-1),f[key].ravel(),rtol=1e-6)
    fixed = []
    if mode=="feedback":
        audit,pool = {},[]
        weights.update({k:live.load(k,policy) for k in ("diffusion","act")})
    elif mode=="initial":
        audit,pool = starts(mj,m,cal,scenes,q,tr,ep,fr)
    else:
        pool = []
        audit,fixed = validation_cases(mj,m,cal,scenes,q,tr,ep,fr,mode)
    print(audit,len(fixed),flush=True)
    report = dict(source=digest(Path(__file__)),policy=digest(Path(live.__file__)),model=weights["bc"][2],
                  scene=replay.SCENE,layouts=live.LAYOUTS,video=replay.VIDEO,split=replay.SPLIT,
                  axes=sim.NAMES,frames=N,fps=FPS,substeps=obj.SUBSTEPS,mujoco=mj.__version__,
                  numpy=np.__version__,torch=str(torch.__version__),eligibility=audit,
                  stats={k:np.asarray(x).tolist() for k,x in stats.items()},runs=[])
    examples = {}
    if mode=="feedback":
        report.update(weights={k:v[2] for k,v in weights.items()},noise=live.models.NOISE,alpha=.2)
    with mj.Renderer(m,height=96,width=128) as renderer:
        for scene in scenes:
            d = mj.MjData(m)
            pick.place(mj,m,d,scene,qa,ua)
            home = d.qpos[qa]
            cases = fixed.copy()
            if mode=="initial":
                cases.extend([(k,home,None,None,None) for k in ("A","D")])
                for name,value in [("edge",stats["train_min"][3]+.001),("median",np.median(q[tr,3]))]:
                    pose = home.copy()
                    pose[3] = cal.lerobot_position_to_sim_radians(sim.NAMES[3],float(value))
                    assert lo[3]<=pose[3]<=hi[3]
                    cases.append((name,pose,None,None,None))
            for split,key,ix,angles in pool:
                for name in PAIR if mode=="initial" else HISTORY:
                    cases.append((name,angles[0 if name in PAIR else 8],q[ix[::-1]] if name=="C" else None,split,key))
            if mode=="feedback":
                cases = [(k,home,None,None,kind) for kind in ("diffusion","hybrid","act") for k in ("A","D")]
            for name,pose,past,split,key in cases:
                if past is None:
                    past = np.tile(replay.from_angles(cal,pose),(9,1))
                kind = key if mode=="feedback" else "bc"
                row,r = run(mj,m,cal,scene,renderer,opts,weights,stats,name,pose,past,kind)
                row.update(split=split,episode=key if split else None)
                report["runs"].append(row)
                examples.setdefault(f"{kind} {name}",r)
                file = OUT/f"{mode}_seed_{scene['seed']}_{name}_{key}.csv.gz"
                values = {"t_s":np.arange(N)/FPS,**r}
                fields = {k:x.reshape(N,-1) for k,x in values.items()}
                header = ",".join(k if v.shape[1]==1 else f"{k}_{j}" for k,v in fields.items() for j in range(v.shape[1]))
                np.savetxt(file,np.column_stack(list(fields.values())),delimiter=",",fmt="%.10g",comments="",header=header)
                row.update(file=file.name,sha256=digest(file))
                print(scene["seed"],name,key,row["wrist_at_100ms"],row["h99"],row["clipped"],row["arm_deg_step"],flush=True)
    if mode=="feedback":
        fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained",sharey=True)
        for kind,axis in zip(("diffusion","hybrid","act"),axes):
            for label in ("A","D"):
                r=examples[f"{kind} {label}"]
                step=np.rad2deg(r["q_next"][:,:5]-r["q_rad"][:,:5])
                axis.plot(np.arange(N)/FPS,np.sqrt(np.mean(step**2,axis=1)),label=label)
            axis.set(title=f"{kind} | seed 11",xlabel="Observation time (s)")
            axis.legend()
        axes[0].set_ylabel("Arm RMS (deg/step)")
        fig.savefig(OUT/"feedback.png",dpi=135)
    elif examples:
        plot(examples,mode,stats["p99"],stats["val_min"][3])
    report["seconds"]=perf_counter()-start
    (OUT/f"{mode}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1])
