"""Kaggle 9b. Shared 30 Hz batches and reproduction of six frozen initial policies."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase08_activation as activation
from phase08_activation import dp, vf
from phase08_diffusion import act
from phase07_act import bc

INPUT = Path("/kaggle/input")
DATA = {
    "joint": "748dc2ec550883578f2c9dd287b9c4cffe76c4baf924f7c930e3129d5571c256",
    "video": "b966a2d04c2b51f7f6090f9ed7ec08d6803d8bc1050597099b4f7db92ac3393f"
}
# Policy, optimizer, learning rate and initial reference key. No hyperparameter sweep.
CONFIG = {
    "joint": {"bc": ("history","AdamW",1e-3,"bc"),
              "act": ("history","AdamW",5e-4,"act"),
              "diffusion": ("history","Adam",1e-3,"optimization")},
    "video": {"bc": ("history_cnn","AdamW",1e-3,"bc"),
              "act": ("no_cvae","AdamW",5e-4,"act"),
              "diffusion": ("rgb8","AdamW",5e-4,"diffusion")},
}
INITIAL = {
    "bc": "f3dbc85a599d202269fd05aefe50b6b27ca7be5dec167f36a4e790d156ae3539",
    "act": "f3a9bfec153276a41a7062af8c3117bdc539a50ce7440c00d5904b024d7df187",
    "diffusion": "267aa898c13e1c68f81419f0420d059756b068c730859bbfff918efbe12fd23f",
    "optimization": "d4d0a28f9ddf3a3e9e8a67ed53d31d20cc1c8bf0cd4882a6dc432696c824f7c7",
}
SEED, NOISE = 43, 803
K, STEPS = 8, 8


def sources():
    return {m.__name__:vf.digest(Path(m.__file__)) for m in (activation,dp,act,bc,vf)}


def read(mode,device):
    path, = INPUT.rglob(f"full_{mode}.json")
    assert vf.digest(path)==DATA[mode]
    report = json.loads(path.read_text())
    assert report["split_sha256"]==vf.SPLIT and report["mode"]==mode
    assert (report["fps"],report["chunk"],report["history"])==(30,8,8)
    for name,sha in report["files"].items():
        assert vf.digest(path.with_name(name))==sha
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    with np.load(path.with_name("rows.npz"),allow_pickle=False) as f:
        x,q,a = (tensor(f[k]) for k in ("x","q","a"))
        ep,fr,tr,task,video = (f[k] for k in ("ep","frame","train","task","video_rows"))
        stats = {k:tensor(f[k]) for k in ("mean","sd","action_sd","diff_mean","diff_sd")}
    assert tr.dtype==bool and not set(ep[tr]).intersection(ep[~tr])
    assert not np.any((ep[1:]==ep[:-1]) & (fr[1:]!=fr[:-1]+1))
    assert len(video)==26271 and x.shape==(len(ep),54) and q.shape==a.shape==(len(ep),6)
    end = np.r_[np.flatnonzero(ep[:-1]!=ep[1:]),len(ep)-1]
    left = np.repeat(end,np.diff(np.r_[-1,end]))-np.arange(len(ep))
    for part,mask in (("train",tr),("validation",~tr)):
        meta = report["counts"][part]
        assert int(mask.sum())==meta["anchors"] and len(np.unique(ep[mask]))==meta["episodes"]
        assert [int((left[mask]>=j).sum()) for j in range(K)]==meta["valid_by_offset"]
    rgb = None
    if mode=="video":
        with np.load(path.with_name("rows.npz"),allow_pickle=False) as f:
            for key in ("rgb_mean","rgb_sd"):
                stats[key] = tensor(f[key]).view(1,2,3,1,1)
        rgb = torch.from_numpy(np.load(path.with_name("rgb.npy"),allow_pickle=False)).to(device)
        assert rgb.shape==(len(ep),2,96,128,3) and rgb.dtype==torch.uint8
    # Use the same draws at the same camera timestamps in both cohorts.
    noise = torch.randn(len(ep),K,6,generator=torch.Generator().manual_seed(NOISE))
    if mode=="joint":
        noise[video] = torch.randn(len(video),K,6,generator=torch.Generator().manual_seed(NOISE))
    return dict(mode=mode,report=report,x=x,q=q,a=a,ep=ep,frame=fr,tr=tr,task=task,stats=stats,
                rgb=rgb,noise=noise.to(device),left=torch.as_tensor(left,device=device),
                ab=dp.schedule(device),offset=torch.arange(K,device=device),paired=video,
                train=torch.from_numpy(np.flatnonzero(tr)).to(device),
                val=torch.from_numpy(np.flatnonzero(~tr)).to(device))


def make(mode,kind):
    name = CONFIG[mode][kind][0]
    torch.manual_seed(SEED)
    if kind=="bc":
        return bc.Policy(name)
    if kind=="act":
        return act.ACT(name)
    if mode=="joint":
        return activation.make("gelu",SEED)
    return dp.Diffusion(name)


def initial(mode,kind,device):
    name,_,_,ref = CONFIG[mode][kind]
    path, = INPUT.rglob(ref+"_gpu.json")
    assert vf.digest(path)==INITIAL[ref]
    report = json.loads(path.read_text())
    key = ("adam" if ref=="optimization" else name)+f"_{SEED}"
    row = report["runs"][key]
    ck = torch.load(path.with_name(key+".pt"),map_location="cpu",weights_only=True)
    assert ck.get("config",ck.get("name"))==name and ck["seed"]==SEED
    assert ck["split_sha256"]==vf.SPLIT and ck["check_sha256"]==report["check_sha256"]
    assert ck["epoch"]==row["best_epoch"]
    if ref=="optimization":
        assert ck["activation"]=="gelu" and ck["optimizer"]=="adam"
    model = make(mode,kind)
    model.load_state_dict(ck["state_dict"],strict=True)
    stats = {k:v.float().to(device) for k,v in ck["stats"].items()}
    p = row["curve"][ck["epoch"]-1]
    score = p["val_rmse"] if kind=="bc" else p["validation"]["step_rmse"][0]
    return model.to(device).eval(),stats,score,ck["epoch"]


def inputs(d,idx,stats):
    x = d["x"][idx]
    if stats is not d["stats"]:
        raw = x*d["stats"]["sd"]+d["stats"]["mean"]
        x = (raw-stats["mean"])/stats["sd"]
    images = None
    if d["rgb"] is not None:
        images = d["rgb"][idx].permute(0,1,4,2,3).float()/255
        images = (images-stats["rgb_mean"])/stats["rgb_sd"]
    return x,images


def targets(d,idx):
    # Clamp before gathering, then mask the repeated last command.
    lag = d["offset"][None,:]
    remaining = d["left"][idx,None]
    valid = lag<=remaining
    future = idx[:,None]+torch.minimum(lag,remaining)
    y = (d["a"][future]-d["q"][idx,None])/d["stats"]["action_sd"]
    return y.masked_fill(~valid[:,:,None],0),valid


def losses(net,kind,d,idx):
    stats = d["stats"]
    x,images = inputs(d,idx,stats)
    if kind=="bc":
        y = (d["a"][idx]-d["q"][idx])/stats["action_sd"]
        return (net(x,images)-y).square().mean(1)
    y,valid = targets(d,idx)
    if kind=="act":
        pred,kl = net(x,images,y,valid)
        return act.objective(pred,kl,y,valid)[0]
    t = torch.randint(1,dp.T+1,(len(idx),),device=x.device)
    eps = torch.randn_like(y)
    z = ((y-stats["diff_mean"])/stats["diff_sd"]).masked_fill(~valid[:,:,None],0)
    noisy = dp.forward_noise(z,eps,d["ab"][t,None,None])
    loss = (net(x,images,noisy,t)-eps).square().masked_fill(~valid[:,:,None],0)
    return loss.sum((1,2))/(6*valid.sum(1))


@torch.no_grad()
def predict(net,kind,d,idx,stats,noise=None):
    """Return the first command minus current state in native dataset units."""
    x,images = inputs(d,idx,stats)
    if kind=="bc":
        z = net(x,images)
    elif kind=="act":
        z = net(x,images)[0][:,0]
    else:
        eps = d["noise"][idx] if noise is None else noise
        y = net.sample(x,images,eps,STEPS)
        z = y[:,0]*stats["diff_sd"]+stats["diff_mean"]
    return z*stats["action_sd"]


def check():
    start = perf_counter()
    torch.set_num_threads(2)
    report = dict(source_sha256=vf.digest(Path(__file__)),sources=sources(),inputs=DATA,
                  split_sha256=vf.SPLIT,initial=INITIAL,config=CONFIG,torch=str(torch.__version__),
                  numpy=np.__version__,seed=SEED,checks={})
    keys = None
    for mode in CONFIG:
        d = read(mode,"cpu")
        p = d["paired"]
        common = np.column_stack([d[k][p] for k in ("ep","frame","tr","task")])
        if keys is not None:
            assert np.array_equal(common,keys)
        keys = common
        anchors = p[(d["frame"][p]>=12)&(d["frame"][p]%6==0)]
        val = ~d["tr"][anchors]
        assert len(anchors)==4317 and int(val.sum())==490
        rows = torch.from_numpy(anchors[val])
        idx = torch.cat([d["train"][:2],d["train"][d["left"][d["train"]]==0][:2]])
        y,mask = targets(d,idx)
        assert mask[-2:].sum()==2 and torch.all(y[~mask]==0)
        torch.testing.assert_close(y[:,0],(d["a"][idx]-d["q"][idx])/d["stats"]["action_sd"])
        for kind in CONFIG[mode]:
            model = make(mode,kind).train()
            loss = losses(model,kind,d,idx)
            assert loss.shape==(4,) and torch.isfinite(loss).all()
            loss.mean().backward()
            assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.parameters())
            model.eval()
            assert torch.isfinite(predict(model,kind,d,idx,d["stats"])).all()
            old,stats,expected,epoch = initial(mode,kind,"cpu")
            scores = []
            for seed in ((803,804,805) if kind=="diffusion" else (803,)):
                noise = torch.randn(4317,16,6,generator=torch.Generator().manual_seed(seed))[val,:8]
                out = torch.cat([predict(old,kind,d,b,stats,z) for b,z in zip(rows.split(64),noise.split(64),strict=True)])
                diff = (out-(d["a"][rows]-d["q"][rows]))/stats["action_sd"]
                scores.append(diff.double().square().mean().sqrt().item())
            gap = abs(float(np.mean(scores))-expected)
            print(mode,kind,epoch,expected,scores,gap,flush=True)
            assert gap<1e-4
            report["checks"][mode+"_"+kind] = dict(initial_epoch=epoch,expected=expected,replayed=scores,
                gap=gap,parameters=sum(p.numel() for p in model.parameters()),finite_gradients=True)
        del d
    report["seconds"] = perf_counter()-start
    Path("/kaggle/working/full_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    check()
