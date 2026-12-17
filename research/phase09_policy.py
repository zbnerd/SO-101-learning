"""Kaggle CPU. Run frozen camera policies in MuJoCo, with no scripted commands."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import phase09_models as models
import phase09_pick as pick
from phase09_pick import obj, replay, sim, digest, INPUT, OUT

LAYOUTS = "2899600d5f0686e339b92fcc5d6af5a08bfa35fb200a98e96ea85272e208250c"
POLICY = "6a2c006b442a8e1300e297fd98e9f3c8618e59f98cc4c62e7bf961571599ed25"
FPS = 30
STEPS = FPS * 48
CORNERS = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]) * obj.HALF[:,None,:]


def load(kind, policy):
    if kind == "act":
        # The full 9b ACT was not exported. Use the verified Phase 7 RGB checkpoint.
        net, stats, _, epoch = models.initial("video","act","cpu")
        path, = INPUT.rglob("no_cvae_43.pt")
        assert epoch == 14
    else:
        path, = INPUT.rglob(policy[kind+"_file"])
        assert digest(path) == policy[kind+"_sha256"]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["input_sha256"] == models.DATA["video"] and ck["split_sha256"] == models.vf.SPLIT
        assert (ck["mode"],ck["kind"],ck["config"]) == ("video",kind,models.CONFIG["video"][kind][0])
        assert ck["seed"] == models.SEED and ck["epoch"] == {"bc":8,"diffusion":29}[kind]
        epoch = ck["epoch"]
        net = models.make("video",kind)
        net.load_state_dict(ck["state_dict"],strict=True)
        stats = ck["stats"]
    assert stats["mean"].numel() == 54 and stats["action_sd"].numel() == 6
    assert (stats["sd"]>0).all() and (stats["rgb_sd"]>0).all()
    return net.eval(),stats,dict(file=path.name,sha256=digest(path),epoch=epoch)


def predict(kind, weights, history, images, noise, alpha):
    # The only scene information provided to the networks is RGB and proprioception.
    q = history[0]
    raw = torch.from_numpy(np.concatenate([q, (q-history[1:]).reshape(-1)]))[None]
    rgb = torch.from_numpy(images)[None].permute(0,1,4,2,3).float()/255
    assert raw.shape == (1,54) and rgb.shape == (1,2,3,96,128)
    def residual(key):
        net, stats, _ = weights[key]
        x = (raw-stats["mean"])/stats["sd"]
        im = (rgb-stats["rgb_mean"])/stats["rgb_sd"]
        if key == "bc":
            z = net(x,im)
        elif key == "act":
            z = net(x,im)[0][:,0]
        else:
            z = net.sample(x,im,noise,models.STEPS)[:,0]*stats["diff_sd"]+stats["diff_mean"]
        return z*stats["action_sd"]
    if kind == "hybrid":
        delta = (1-alpha)*residual("bc")+alpha*residual("diffusion")
    else:
        delta = residual(kind)
    assert delta.shape == (1,6) and torch.isfinite(delta).all()
    return q+delta[0].numpy()


def observe(mj, renderer, opts, d):
    pair = []
    for name in sim.CAMERAS:
        renderer.update_scene(d,camera=name,scene_option=opts)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        pair.append(renderer.render())
    return np.stack(pair)


def trial(mj, cal, m, renderer, opts, scene, kind, weights, alpha):
    qa,ua,lo,hi = sim.indices(mj,m)
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    ids = np.array([m.body(n).id for n in obj.ITEMS])
    fingers = [m.body(n).id for n in ("gripper","moving_jaw_so101_v1")]
    pads = [m.geom(n).id for n in ("left_pad","right_pad")]
    table,bin_id = m.geom("table").id,m.body("bin").id
    native = np.array([cal.lerobot_position_bounds(n) for n in sim.NAMES]).T
    history = np.zeros((9,6),np.float32)
    noise = torch.randn(STEPS,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    frames = [d.qpos.copy()]
    commands, timings, distances, heights, contacts, settled, hits = [],[],[],[],[],[],[]
    clips = np.zeros(2,int)
    previous = d.xpos[ids].copy()
    assert np.all(np.linalg.norm(previous[:,:2]-scene["bin_xy"],axis=1) >
                  obj.BIN_RADIUS+.004+np.linalg.norm(obj.HALF[:,:2],axis=1))
    for t in range(STEPS):
        start = perf_counter()
        history[1:] = history[:-1].copy()
        history[0] = replay.from_angles(cal,d.qpos[qa])
        if not t:
            history[1:] = history[0]
        images = observe(mj, renderer, opts, d)
        if not t:
            assert images.dtype == np.uint8 and min(images.std(axis=(1,2,3)))>1
            first_rgb = images.copy()
        before = perf_counter()
        desired = predict(kind,weights,history,images,noise[t:t+1],alpha)
        after = perf_counter()
        angles = replay.to_angles(cal,[desired])[0]
        d.ctrl[ua] = np.clip(angles,lo,hi)
        clips += [np.any((desired<native[0])|(desired>native[1])),np.any((angles<lo)|(angles>hi))]
        commands.append(d.ctrl[ua].copy())
        timings.append([after-before,perf_counter()-start])
        mj.mj_step(m,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        frames.append(d.qpos.copy())

        # Read-only diagnostics after the control step. No reward or pose goes back to predict().
        pos = d.xpos[ids]
        distances.append(np.linalg.norm(pos-d.geom_xpos[pads].mean(0),axis=1))
        heights.append(pos[:,2].copy())
        touch = np.zeros((4,2),bool)
        hit = np.zeros(2,bool)
        for ga,gb in d.contact.geom:
            for a,b in ((ga,gb),(gb,ga)):
                body = m.geom_bodyid[a]
                if body in fingers:
                    touch[ids==m.geom_bodyid[b],fingers.index(body)] = True
                    hit |= [b==table,m.geom_bodyid[b]==bin_id]
        contacts.append(touch.sum(1))
        hits.append(hit)
        # All eight corners of each oriented bounding box must project into the disk.
        offset = CORNERS @ d.xmat[ids].reshape(4,3,3).transpose(0,2,1)
        xy = pos[:,None,:2] + offset[:,:,:2] - scene["bin_xy"]
        inside = (np.linalg.norm(xy,axis=2).max(1)<=obj.BIN_RADIUS+.001)
        inside &= (pos[:,2]>.003)&(pos[:,2]<obj.HEIGHT)
        speed = np.linalg.norm(pos-previous,axis=1)*FPS
        settled.append(inside & ~touch.any(1) & (speed<.04))
        previous = pos.copy()
        if t in (0,299,899):
            print(kind,scene["seed"],t+1,np.mean(timings,axis=0)*1000,flush=True)
    assert abs(d.time-STEPS/FPS)<1e-6
    distances, heights, contacts, hits = map(np.asarray,(distances,heights,contacts,hits))
    lift = (heights>obj.HALF[:,2]+.025)&(contacts==2)
    grasp = (lift[2:] & lift[1:-1] & lift[:-2]).any(0)
    placed = np.all(settled[-15:],axis=0)
    poses = np.array(frames)
    scores = dict(steps=STEPS,seconds=d.time,grasp=grasp.tolist(),placed=placed.tolist(),
                  success=bool((grasp & placed).all()),touch_frames=(contacts>0).sum(0).tolist(),
                  two_finger_frames=(contacts==2).sum(0).tolist(),max_z_mm=(1000*heights.max(0)).tolist(),
                  nearest_frame=(distances.argmin(0)+1).tolist(),min_mm=(1000*distances.min(0)).tolist(),
                  hand_contacts=dict(table=int(hits[:,0].sum()),bin=int(hits[:,1].sum())),
                  clipped_frames=clips.tolist(),joint_span_deg=np.rad2deg(np.ptp(poses[:,qa],axis=0)).tolist(),
                  p50_p95_ms=np.percentile(np.array(timings)*1000,[50,95],axis=0).T.tolist(),
                  first_ctrl_rad=commands[0].tolist(),last_ctrl_rad=commands[-1].tolist(),
                  commands_sha256=hashlib.sha256(np.array(commands).tobytes()).hexdigest())
    return scores,poses,first_rgb,np.array(commands)


@torch.inference_mode()
def main(kinds):
    from PIL import Image
    start = perf_counter()
    torch.set_num_threads(1)
    path, = INPUT.rglob("scene_check.json")
    layouts, = INPUT.rglob("pick.json")
    card, = INPUT.rglob("policy.json")
    assert digest(path)==replay.SCENE and digest(layouts)==LAYOUTS and digest(card)==POLICY
    policy = json.loads(card.read_text())
    assert policy["selected_alpha"] == .2
    root = path.with_name("sim_assets")
    for f,sha in json.loads(path.read_text())["files"].items():
        assert digest(root/f)==sha
    mj, cal = sim.runtime(root)
    model = obj.build(mj,root,circular=True)
    # Keep the jaw surfaces, render simplified arm links for CPU camera observations.
    model.vis.quality.offsamples = 1
    model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    scenes = [{k:r["scene"][k] for k in ("seed","bin_xy","bin_yaw","objects_xy")}
              for r in json.loads(layouts.read_text())["episodes"]]
    assert tuple(s["seed"] for s in scenes) == pick.SEEDS
    required = set(kinds)-{"hybrid"}
    if "hybrid" in kinds:
        required.update(("bc","diffusion"))
    weights = {k:load(k,policy) for k in sorted(required)}
    print("Restored", {k:v[2] for k,v in weights.items()},flush=True)
    with mj.Renderer(model,height=96,width=128) as renderer:
        for kind in kinds:
            rows,tracks,views,commands = [],[],[],[]
            tic = perf_counter()
            for scene in scenes:
                scores,poses,images,ctrl = trial(mj,cal,model,renderer,opts,scene,kind,weights,policy["selected_alpha"])
                rows.append(dict(scene=scene,scores=scores))
                tracks.append(poses.round(6).tolist())
                views.append(np.concatenate(images,axis=1))
                commands.append(ctrl)
                print(kind,scene["seed"],scores,flush=True)
            names = ("bc","diffusion") if kind=="hybrid" else (kind,)
            data = dict(kind=kind,weights={n:weights[n][2] for n in names},fps=FPS,substeps=obj.SUBSTEPS,
                        alpha=policy["selected_alpha"] if kind=="hybrid" else None,
                        noise_seed=models.NOISE if "diffusion" in names else None,
                        source_sha256=digest(Path(__file__)),geometry_sha256=digest(Path(obj.__file__)),
                        pick_sha256=digest(Path(pick.__file__)),models_sha256=digest(Path(models.__file__)),
                        sources=models.sources(),policy_sha256=POLICY,layouts_sha256=LAYOUTS,
                        split_sha256=models.vf.SPLIT,revision=sim.REV,reference=replay.SCENE,
                        mujoco=mj.__version__,numpy=np.__version__,torch=str(torch.__version__),
                        renderer=os.environ["MUJOCO_GL"],items=obj.ITEMS,bin_radius=obj.BIN_RADIUS,
                        episodes=rows,seconds=perf_counter()-tic)
            (OUT/f"{kind}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
            with gzip.open(OUT/f"{kind}_plot.json.gz","wt") as f:
                json.dump(dict(results=data,curves=tracks),f,separators=(",",":"),allow_nan=False)
            np.save(OUT/f"{kind}_commands.npy",np.stack(commands),allow_pickle=False)
            Image.fromarray(np.concatenate(views,axis=0)).save(OUT/f"{kind}_cameras.png")
    print("elapsed seconds",perf_counter()-start,flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
