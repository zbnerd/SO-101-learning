"""9r-a. Frozen one-step prediction on 9n simulation Validation only, private CPU."""
import platform
import json
from time import perf_counter

import numpy as np
import torch

import phase09_policy as policy
import phase09_scale as scale
from phase09_scale_roll import read, h, KINDS


def score(seed, key, q, a, pred, cpu_s):
    """Degrees reported only after mapping both domains to joint radians."""
    error = np.rad2deg(pred-a)
    assert q.shape == a.shape == pred.shape and np.isfinite(error).all()
    changes = np.diff(a, axis=0, prepend=a[:1])
    moving = np.max(np.abs(changes[:,:5]), axis=1) >= np.deg2rad(.5)
    closing = changes[:,5] <= -.001
    # Direction relative to current q differs from a change between consecutive commands.
    out = dict(seed=seed, key=key, frames=len(q), moving=int(moving.sum()),
               closing=int(closing.sum()), predict_s=cpu_s,
               expert_closer=int((closing & (a[:,5]<q[:,5])).sum()),
               closure_direction=int((closing & (pred[:,5]<q[:,5])).sum()))
    for name, x in (("all", error), ("arm", error[:,:5]), ("jaw", error[:,5]),
                    ("moving", error[moving]), ("closing", error[closing,5])):
        out[name+"_sse"] = float(np.sum(x*x))
        out[name+"_n"] = x.size
    return out


def forward(kind, model, inputs, images, noise):
    net, stats, _ = model
    x = (torch.as_tensor(scale.episode(inputs),dtype=torch.float32)-stats["mean"])/stats["sd"]
    data = dict(x=x, rgb=images, noise=noise, stats=stats)
    assert torch.isfinite(x).all()
    start = perf_counter()
    y = torch.cat([policy.models.predict(net,kind,data,b,stats)
                   for b in torch.arange(len(inputs)).split(64)])
    elapsed = perf_counter()-start
    assert y.shape==inputs.shape and torch.isfinite(y).all()
    return inputs+y.numpy(), elapsed


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    path, = policy.INPUT.rglob("policy.json")
    assert policy.digest(path)==policy.POLICY
    card = json.loads(path.read_text())
    real = {k:policy.load(k,card) for k in KINDS}
    supplied = [read(k+"_100") for k in KINDS]
    split = supplied[0][2]
    assert all(s==split for _,_,s in supplied)
    synth = {k:w[k] for k,w,_ in supplied}
    signature = {}
    for k in KINDS:
        def shapes(pair):
            return {name:list(t.shape) for name,t in pair[0].state_dict().items()}
        assert shapes(real[k])==shapes(synth[k])
        signature[k] = dict(real=real[k][2]["sha256"], synth=synth[k][2]["sha256"],
                            tensors=len(shapes(real[k])),parameters=sum(p.numel() for p in real[k][0].parameters()))
    mj,cal,*_ = policy.replay.scene(False)
    val = sorted(scale.files("validation"), key=lambda r:int(r["seed"]))
    assert [int(r["seed"]) for r in val]==split["validation"]
    assert len(val)==13 and not set(split["validation"]).intersection(split["train"])
    n = split["validation_frames"]
    assert n==11053
    noise = torch.randn(n,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    offset, rows, audit = 0, [], []
    for row in val:
        seed = int(row["seed"])
        assert policy.digest(row["path"])==row["sha256"]==split["files"][row["file"]]
        with np.load(row["path"], allow_pickle=False) as f:
            q,a,images = f["q"], f["action"], torch.from_numpy(f["rgb"])
            assert np.array_equal(a,f["subcommands"][:,-1])
            np.testing.assert_allclose(f["timestamp"],np.arange(len(q))*.0333334,atol=1e-8,rtol=0)
        assert images.shape==(len(q),2,96,128,3) and images.dtype==torch.uint8
        native = np.stack([policy.replay.from_angles(cal,r) for r in q])
        rad = policy.replay.to_angles(cal,native)
        audit.append(dict(seed=seed,frames=len(q),sha256=row["sha256"],
                          roundtrip_max_rad=float(np.max(abs(rad-q)))))
        np.testing.assert_allclose(rad,q,rtol=0,atol=1e-6)
        rows.append(score(seed,"hold",q,a,q,0.))
        for key,models,inputs in (("real",real,native),("sim100",synth,q)):
            for kind in KINDS:
                output,cost = forward(kind,models[kind],inputs,images,noise[offset:offset+len(q)])
                pred = policy.replay.to_angles(cal,output) if key=="real" else output
                rows.append(score(seed,key+"_"+kind,q,a,pred,cost))
        offset += len(q)
        print(seed,offset,flush=True)
    assert n==offset==11053
    h.write("episode_errors.csv",rows)
    info = dict(python=platform.python_version(),models=signature,cal=policy.sim.CAL,cameras=policy.sim.CAMERAS,
                joints=policy.sim.NAMES,split=split["split_sha256"],frames=n,
                validation=audit,noise=policy.models.NOISE,torch=str(torch.__version__),
                numpy=np.__version__,mujoco=mj.__version__,threads=3)
    (h.OUT/"source_audit.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    main()
