"""Kaggle CPU. Hold one BC input at its initial value while all joints move freely."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_wrist as probe
from phase09_wrist import (servo, live, sim, pick, obj, replay, digest, INPUT, OUT,
                           STEPS, FPS, S, W, first, write)

REFERENCE = "3b16599546e76ff03ebdffddb2bec2fb6e8480493cdf88f664bc06d0073b1c90"


def trial(mj, cal, model, renderer, opts, scene, weights, axis, saved, floor):
    qa, ua, lo, hi = sim.indices(mj,model)
    d = mj.MjData(model)
    pick.place(mj,model,d,scene,qa,ua)
    h = np.tile(replay.from_angles(cal,d.qpos[qa]),(9,1)).astype(np.float32)
    initial = h[0].copy()
    track = [d.qpos[qa].copy()]
    downward, clipped = [], []
    net, stats, _ = weights["bc"]
    audit = 0.
    for t in range(STEPS):
        h[1:] = h[:-1].copy()
        h[0] = replay.from_angles(cal,d.qpos[qa])
        h[1:,:5] = h[0,:5]
        rgb = live.observe(mj,renderer,opts,d)
        # Only change the encoder feature. Preserve the real q in q + residual.
        raw = np.r_[h[0], (h[0]-h[1:]).ravel()]
        assert not raw[6:].reshape(8,6)[:,:5].any()
        raw[axis] = initial[axis]
        x = (torch.from_numpy(raw)[None]-stats["mean"])/stats["sd"]
        im = torch.from_numpy(rgb[None]).permute(0,1,4,2,3).float()/255
        delta = net(x,(im-stats["rgb_mean"])/stats["rgb_sd"])*stats["action_sd"]
        desired = h[0]+delta[0].numpy()
        if t in (0,30,60,90):
            edited = h.copy()
            edited[:,axis] = initial[axis]
            pred = live.predict("bc", weights, edited, rgb, None, 0.)
            audit = max(audit,float(abs((pred-edited[0])-delta[0].numpy()).max()))
            assert audit<1e-4
        raw_goal = replay.to_angles(cal,[desired])[0]
        d.ctrl[ua] = np.clip(raw_goal,lo,hi)
        clipped.append((d.ctrl[ua[:5]]!=raw_goal[:5]).any())
        downward.append(bool(d.ctrl[ua[W]]<d.qpos[qa[W]]-1e-8))
        mj.mj_step(model,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(model,d)
        assert not np.any(d.warning.number) and np.isfinite(d.qpos).all()
        track.append(d.qpos[qa].copy())
    q = np.stack(track)[:,:5]
    np.testing.assert_allclose(q[:2],saved[:2],atol=1e-7,rtol=0)
    deg = np.rad2deg(q)
    bound = np.rad2deg(lo[S])+1
    crossed = first(deg[:,W]<floor)
    return deg, dict(shoulder_hit=first(deg[:,S]<=bound),shoulder_min=deg[:,S].min(),
                     wrist_entry=crossed, wrist_min=deg[:,W].min(),wrist_final=deg[-1,W],
                     wrist_below=int((deg[1:,W]<floor).sum()),wrist_down=sum(downward),
                     elbow_final=deg[-1,2],shoulder_final=deg[-1,S],arm_clip=int(sum(clipped)),
                     max_residual_error=audit)


@torch.inference_mode()
def main():
    tick = perf_counter()
    torch.set_num_threads(1)
    ref, = INPUT.rglob("wrist.json")
    assert digest(ref)==REFERENCE
    prior = json.loads(ref.read_text())
    assert digest(Path(probe.__file__))==prior["source"]
    card, = INPUT.rglob("policy.json")
    base, = INPUT.rglob("bc.json")
    assert digest(base)==servo.BASE and digest(card)==live.POLICY
    weights = {"bc":live.load("bc",json.loads(card.read_text()))}
    assert weights["bc"][2]==prior["weights"]
    mj,cal,*_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    rows, trace = [], []
    for label, sha in prior["mask"].items():
        path, = INPUT.rglob(f"mask_{label}.json")
        assert digest(path)==sha
        meta = json.loads(path.read_text())
        assert meta["source"]==digest(Path(servo.__file__))
        model = obj.build(mj,root,circular=True)
        model.vis.quality.offsamples = 1
        model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
        if label=="C":
            servo.resp.configure(mj,model,cal,meta["settings"])
        with mj.Renderer(model,height=96,width=128) as renderer:
            for e,r in zip(json.loads(base.read_text())["episodes"],meta["episodes"],strict=True):
                scene = e["scene"]
                assert scene["seed"]==r["seed"]
                for axis in (2,W):
                    q,metrics = trial(mj,cal,model,renderer,opts,scene,weights,axis,
                                      np.array(r["q_arm_rad"]),prior["references"]["validation_min_deg"])
                    key = dict(condition=label,seed=r["seed"],input_fixed=sim.NAMES[axis])
                    rows.append(dict(**key,**metrics))
                    for t,p in enumerate(q):
                        trace.append(dict(**key,frame=t,wrist_deg=p[W],shoulder_deg=p[S],elbow_deg=p[2]))
                    print(label,r["seed"],axis,metrics["shoulder_hit"],metrics["wrist_min"],flush=True)
    assert len(rows)==20
    write("input.csv",rows)
    write("trace.csv",trace)
    report = dict(source=digest(Path(__file__)),prior=REFERENCE,weights=prior["weights"],steps=STEPS,
                  fps=FPS,substeps=obj.SUBSTEPS,numpy=np.__version__,mujoco=mj.__version__,
                  torch=str(torch.__version__),seconds=perf_counter()-tick)
    (OUT/"input.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
