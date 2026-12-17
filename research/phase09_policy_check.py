"""Kaggle CPU. Compare the online policy interface to the 9b offline predictor on Train."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_policy as live
from phase09_policy import INPUT, OUT, digest, models, replay, sim, obj


@torch.inference_mode()
def main():
    start = perf_counter()
    torch.set_num_threads(1)
    path, = INPUT.rglob("full_video.json")
    card, = INPUT.rglob("policy.json")
    scene, = INPUT.rglob("scene_check.json")
    assert digest(path)==models.DATA["video"] and digest(card)==live.POLICY and digest(scene)==replay.SCENE
    report = json.loads(path.read_text())
    assert report["split_sha256"]==models.vf.SPLIT
    for name,sha in report["files"].items():
        assert models.vf.digest(path.with_name(name))==sha
    policy = json.loads(card.read_text())
    with np.load(path.with_name("rows.npz"),allow_pickle=False) as z:
        q,train,ep,fr = (z[n] for n in ("q","train","ep","frame"))
        ids = np.flatnonzero(train & np.isin(fr,[0,1,4,8,30,90]))
        stats = {n:torch.as_tensor(z[n],dtype=torch.float32) for n in
                 ("mean","sd","action_sd","rgb_mean","rgb_sd","diff_mean","diff_sd")}
        for k in ("rgb_mean","rgb_sd"):
            stats[k] = stats[k].view(1,2,3,1,1)
        x = torch.as_tensor(z["x"][ids],dtype=torch.float32)
    assert len(np.unique(ep[ids]))==34
    rgb = np.load(path.with_name("rgb.npy"),mmap_mode="r",allow_pickle=False)[ids]
    d = dict(stats=stats,x=x,rgb=torch.from_numpy(rgb))
    weights = {k:live.load(k,policy) for k in ("bc","diffusion","act")}
    for key in ("bc","diffusion"):
        for k,v in stats.items():
            torch.testing.assert_close(weights[key][1][k],v,atol=0,rtol=0)
    # Reconstruct online histories one step at a time, without using the cached features.
    histories,buf,keep = [],np.zeros((9,6),np.float32),set(ids)
    for i in np.flatnonzero(train):
        if fr[i]==0:
            buf[:] = q[i]
        else:
            assert ep[i-1]==ep[i] and fr[i-1]+1==fr[i]
            buf[1:] = buf[:-1].copy()
            buf[0] = q[i]
        if i in keep:
            histories.append(buf.copy())
    noise = torch.randn(len(ids),8,6,generator=torch.Generator().manual_seed(models.NOISE))
    residual = {}
    for k,(net,normalization,_) in weights.items():
        residual[k] = torch.cat([models.predict(net,k,d,i,normalization,noise[i])
                                 for i in torch.arange(len(ids)).split(32)]).numpy()
    alpha = policy["selected_alpha"]
    residual["hybrid"] = (1-alpha)*residual["bc"]+alpha*residual["diffusion"]
    gaps = {}
    for k,delta in residual.items():
        commands = np.array([live.predict(k,weights,h,rgb[t],noise[t:t+1],alpha)
                             for t,h in enumerate(histories)])
        gaps[k] = float(abs(commands-(q[ids]+delta)).max())
        print(k,gaps[k],flush=True)
    root = scene.with_name("sim_assets")
    for f,sha in json.loads(scene.read_text())["files"].items():
        assert digest(root/f)==sha
    mj,cal = sim.runtime(root)
    _,_,lo,hi = sim.indices(mj,obj.build(mj,root,circular=True))
    angles = replay.to_angles(cal,q[train])
    diff = np.abs(angles-np.clip(angles,lo,hi))
    back = np.array([replay.from_angles(cal,v) for v in np.clip(angles,lo,hi)])
    home = np.array([0.,-1.03,1.03,.60,.047,obj.OPEN])
    home_gap = float(np.max(abs(replay.to_angles(cal,[replay.from_angles(cal,home)])[0]-home)))
    result = dict(source_sha256=digest(Path(__file__)),policy_source=digest(Path(live.__file__)),
                  video=live.models.DATA["video"],split=models.vf.SPLIT,torch=str(torch.__version__),
                  numpy=np.__version__,mujoco=mj.__version__,noise=models.NOISE,train_frames=len(angles),
                  samples=len(ids),episodes=len(np.unique(ep[ids])),max_native_gap=gaps,
                  tolerance=.001,interface_passed=bool(max(gaps.values())<.001),
                  home_roundtrip_rad=home_gap,train_clipped_rows=int((diff>1e-8).any(1).sum()),
                  train_clipped_by_axis=(diff>1e-8).sum(0).tolist(),
                  train_roundtrip_mae=np.abs(back-q[train]).mean(0).tolist(),
                  seconds=perf_counter()-start)
    (OUT/"interface.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)


if __name__=="__main__":
    main()
