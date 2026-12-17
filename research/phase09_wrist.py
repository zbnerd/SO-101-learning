"""Kaggle CPU. Diagnose residual BC commands with the five arm histories masked."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_servo as servo
from phase09_servo import live, sim, pick, obj, replay, digest, INPUT, OUT, FPS

MASK = {"A":"014e1aa5c690e9201f19d1e6547d2fc6f9f9de192592a6b26bd06bab40bb65d8",
        "C":"9bf5257e4672a7151c5d299048ead6f80a283d76b87a734143a61b4daa6f6f04"}
W, S = 3, 1
STEPS = 4 * FPS


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def encode(net, stats, rgb):
    images = torch.from_numpy(rgb).permute(0,1,4,2,3).float()/255
    images = (images-stats["rgb_mean"])/stats["rgb_sd"]
    return net.encoder(images.flatten(0,1)).reshape(len(rgb),2,64)


def references(cal, weights, home):
    """One fixed real image pair per Train episode, nearest the starting joint state."""
    net, stats, _ = weights["bc"]
    card, = INPUT.rglob("full_video.json")
    assert digest(card)==replay.VIDEO
    meta = json.loads(card.read_text())
    assert meta["split_sha256"]==replay.SPLIT
    for name in ("rows.npz","rgb.npy"):
        assert digest(card.with_name(name))==meta["files"][name]
    with np.load(card.with_name("rows.npz"),allow_pickle=False) as data:
        q, tr, ep = (data[k] for k in ("q","train","ep"))
    assert tr.sum()==23289 and (~tr).sum()==2982
    sd = stats["sd"].reshape(-1)[:6].numpy()
    dist = np.linalg.norm((q-home)/sd,axis=1)
    chosen = []
    for episode in np.unique(ep[tr]):
        ix = np.flatnonzero(tr & (ep==episode))
        chosen.append(ix[dist[ix].argmin()])
    assert len(chosen)==34 and tr[chosen].all()
    rgb = np.load(card.with_name("rgb.npy"),mmap_mode="r",allow_pickle=False)[chosen]
    floors = [np.rad2deg(cal.lerobot_position_to_sim_radians("wrist_flex",float(q[m,W].min())))
              for m in (tr,~tr)]
    info = dict(train_min_deg=floors[0], validation_min_deg=floors[1], count=len(chosen),
                start_distance_p0_p50_p100=np.percentile(dist[chosen],[0,50,100]).tolist())
    return encode(net,stats,rgb), info


def probe(weights, h, rgb, home, start, real, desired):
    """Change a single input. Return native residuals, without the q skip connection."""
    net, stats, _ = weights["bc"]
    raw = np.r_[h[0],(h[0]-h[1:]).ravel()]
    assert raw.shape==(54,) and not raw[6:].reshape(8,6)[:,:5].any()
    cases = {"observed":raw}
    for j, name in enumerate(sim.NAMES):
        changed = raw.copy()
        changed[j] = home[j]
        cases["reset_"+name] = changed
    cases["no_jaw_history"] = raw.copy()
    cases["no_jaw_history"][11::6] = 0
    cases["reset_pose"] = np.r_[home,raw[6:]]
    cases["start_state"] = np.r_[home,np.zeros(48,dtype=np.float32)]
    x = torch.from_numpy(np.stack(list(cases.values())))
    state = net.state((x-stats["mean"])/stats["sd"])
    current = encode(net,stats,rgb[None])
    def head(s, tokens):
        z = torch.cat((s,tokens.flatten(1)),dim=1)
        return (net.head(z)*stats["action_sd"]).numpy()[:,[W,S]]
    y = head(state,current.expand(len(x),-1,-1))
    out = dict(zip(cases,y))
    # A second implementation of the known network must reproduce live.predict().
    error = float(abs(out["observed"]-(desired-h[0])[[W,S]]).max())
    assert error<1e-4, error
    for name, replacement in (("first",start),("real",real)):
        n = len(replacement)
        for which, channels in (("top",[0]),("wrist",[1]),("both",[0,1])):
            z = current.expand(n,-1,-1).clone()
            z[:,channels] = replacement[:,channels]
            out[name+"_"+which] = head(state[:1].expand(n,-1),z).mean(0)
    return out,error


def record(path, row, threshold, bound):
    p, = INPUT.rglob(row["file"])
    assert digest(p)==row["sha256"]
    data = np.genfromtxt(p,names=True,delimiter=",")
    assert len(data)==300
    np.testing.assert_allclose(data["t_s"],np.arange(300)/FPS,atol=1e-8)
    q = np.rad2deg(np.array(row["q_arm_rad"]))
    assert q.shape==(301,5)
    np.testing.assert_allclose(q[:-1],np.rad2deg(np.stack([data[f"q_{j}"] for j in range(5)],1)),atol=1e-6)
    entry = first(q[:,W]<threshold)
    hit = first(q[:,S]<=bound)
    assert 0<entry<hit<=STEPS
    wanted = np.rad2deg(data["before_3"])-q[:-1,W]
    applied = np.rad2deg(data["ctrl_3"])-q[:-1,W]
    movement = np.diff(q[:,W])
    out = dict(condition=path,seed=row["seed"],entry=entry,hit=hit,
               reentered=int((q[entry:,W]>=threshold).any()),escaped=int((q[hit:,S]>bound).any()),
               initial_w=q[0,W],w_at_hit=q[hit,W],end_w=q[-1,W],end_s=q[-1,S])
    for name, sl in (("early",slice(0,entry)),("before",slice(entry,hit)),
                     ("after",slice(hit,None)),("full",slice(None))):
        out[name+"_n"] = len(wanted[sl])
        for key,v in (("wanted",wanted),("applied",applied),("move",movement)):
            out[f"{name}_{key}_down"] = int((v[sl]<-1e-6).sum())
            out[f"{name}_{key}_mean_deg"] = float(v[sl].mean())
    return out, data, q


def run(mj, cal, model, renderer, opts, scene, weights, real, holding, info, data, qlog):
    qa,ua,lo,hi = sim.indices(mj,model)
    d = mj.MjData(model)
    pick.place(mj,model,d,scene,qa,ua)
    home_rad = d.qpos[qa].copy()
    h = np.tile(replay.from_angles(cal,home_rad),(9,1)).astype(np.float32)
    home = h[0].copy()
    poses = [np.rad2deg(home_rad[:5])]
    samples, audit = [], np.zeros(3)
    for t in range(STEPS if holding else info["hit"]):
        h[1:] = h[:-1].copy()
        h[0] = replay.from_angles(cal,d.qpos[qa])
        h[1:,:5] = h[0,:5]
        rgb = live.observe(mj,renderer,opts,d)
        desired = live.predict("bc",weights,h,rgb,None,0.)
        ctrl = np.clip(replay.to_angles(cal,[desired])[0],lo,hi)
        if holding:
            ctrl[W] = home_rad[W]  # position target only, never write the simulated pose
        else:
            if t==0:
                start = encode(*weights["bc"][:2],rgb[None])
            changes,err = probe(weights,h,rgb,home,start,real,desired)
            audit[0] = max(audit[0],err)
            audit[1] = max(audit[1],max(abs(desired[i]-data[f"target_{i}"][t]) for i in range(6)))
            samples.append(changes)
        d.ctrl[ua] = ctrl
        mj.mj_step(model,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(model,d)
        assert not np.any(d.warning.number) and np.isfinite(d.qpos).all()
        poses.append(np.rad2deg(d.qpos[qa[:5]]))
    poses = np.stack(poses)
    if not holding:
        audit[2] = np.max(abs(poses-qlog[:len(poses)]))
        assert audit[1] < 1e-4 and audit[2] < 1e-5, audit
    return poses, samples, audit


def summarize(info, samples):
    out = []
    for name, sl in (("early",slice(0,info["entry"])),("before",slice(info["entry"],None))):
        section = samples[sl]
        ref = np.stack([x["observed"] for x in section])
        for key in section[0]:
            x = np.stack([s[key] for s in section])
            item = dict(condition=info["condition"], seed=info["seed"], window=name,
                        intervention=key, n=len(x))
            for j,axis in enumerate(("wrist","shoulder")):
                item[axis+"_residual"] = float(x[:,j].mean())
                item[axis+"_change"] = float((x[:,j]-ref[:,j]).mean())
                item[axis+"_negative"] = int((x[:,j]<0).sum())
            out.append(item)
    return out


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main():
    started = perf_counter()
    torch.set_num_threads(1)
    card, = INPUT.rglob("policy.json")
    base, = INPUT.rglob("bc.json")
    assert digest(base)==servo.BASE and digest(card)==live.POLICY
    archive = json.loads(base.read_text())
    assert digest(Path(live.__file__))==archive["source_sha256"]
    weights = {"bc":live.load("bc",json.loads(card.read_text()))}
    assert weights["bc"][2]==archive["weights"]["bc"]
    mj,cal,*_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    report = dict(source=digest(Path(__file__)), baseline=servo.BASE, mask=MASK, policy=live.POLICY,
                  video=replay.VIDEO,split=replay.SPLIT,weights=weights["bc"][2],fps=FPS,
                  steps=STEPS, substeps=obj.SUBSTEPS, torch=str(torch.__version__),
                  mujoco=mj.__version__,numpy=np.__version__,cameras=sim.CAMERAS)
    summaries, effects, traces = [],[],[]
    real = None
    for label,sha in MASK.items():
        path, = INPUT.rglob(f"mask_{label}.json")
        assert digest(path)==sha
        meta = json.loads(path.read_text())
        assert meta["source"]==digest(Path(servo.__file__)) and meta["fps"]==FPS
        model = obj.build(mj,root,circular=True)
        model.vis.quality.offsamples = 1
        model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
        if label=="C":
            servo.resp.configure(mj,model,cal,meta["settings"])
        qa,ua,lo,hi = sim.indices(mj,model)
        bound = np.rad2deg(lo[S])+1
        with mj.Renderer(model,height=96,width=128) as renderer:
            for episode,row in zip(archive["episodes"],meta["episodes"],strict=True):
                scene = episode["scene"]
                assert scene["seed"]==row["seed"]
                if real is None:
                    d = mj.MjData(model)
                    pick.place(mj,model,d,scene,qa,ua)
                    real, report["references"] = references(cal,weights,replay.from_angles(cal,d.qpos[qa]))
                ref = report["references"]
                info,data,q = record(label,row,ref["validation_min_deg"],bound)
                args = mj,cal,model,renderer,opts,scene,weights,real
                _,samples,audit = run(*args,False,info,data,q)
                effects.extend(summarize(info,samples))
                held,_,_ = run(*args,True,info,data,q)
                hit = first(held[:,S]<=bound)
                info.update(held_hit=hit, held_end_s=held[-1,S],held_min_s=held[:,S].min(),
                            held_w_error=abs(held[:,W]-held[0,W]).max(),
                            held_min_w=held[:,W].min(), observed_4s_s=q[STEPS,S],
                            probe_error=audit[0],target_error=audit[1],pose_error_deg=audit[2])
                summaries.append(info)
                for t in range(STEPS+1):
                    traces.append(dict(condition=label,seed=row["seed"],frame=t,
                                       original_w_deg=q[t,W],held_w_deg=held[t,W],
                                       original_s_deg=q[t,S],held_s_deg=held[t,S]))
                print(label,row["seed"],info["entry"],info["hit"],hit,info["held_w_error"],audit,flush=True)
    assert len(summaries)==10
    write("wrist.csv",summaries)
    write("probes.csv",effects)
    write("hold.csv",traces)
    report["seconds"] = perf_counter()-started
    (OUT/"wrist.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
