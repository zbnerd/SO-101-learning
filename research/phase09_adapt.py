"""9r-c CPU pilot. Episode-disjoint source checks, matched batches and no Test selection."""
import json
import platform
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

import phase09_policy as policy
import phase09_models as models
import phase09_scale as scale
from phase09_scale_roll import h, read, KINDS

MODES = ("scratch", "full", "head", "vision", "mix", "state")
UPDATES, BATCH, SEED = 48, 16, 43
PRETRAIN = dict(bc="ec072e3eca9be1c631881cfc350560426bca21c6662a579b860779e52cbdf0d1",
                act="6f21a11adceaba6847dfbf934af610617e245b178e99879c398a5d23cfb82786",
                diffusion="c2c0a12bd069ff9114a131389122ffe0b74319b0c64345a43e41c3d24650a211")


def source(k):
    card, = policy.INPUT.rglob("policy.json")
    assert policy.digest(card)==policy.POLICY
    net, stats, rec = policy.load(k,json.loads(card.read_text()))
    assert rec["sha256"] == PRETRAIN[k]
    return net, stats, rec


def initialize(k, mode, pretrained, seed):
    assert mode in MODES
    # make() sets the original seed. Reset initialization explicitly for other replicates.
    if seed==models.SEED:
        net = models.make("video",k)
    else:
        torch.manual_seed(seed)
        net = {"bc": models.bc.Policy, "act": models.act.ACT,
               "diffusion":models.dp.Diffusion}[k](models.CONFIG["video"][k][0])
    visual = ("vision.", "pos") if k=="act" else ("encoder.",)
    params = net.state_dict()
    assert list(params)==list(pretrained)
    for key,value in params.items():
        assert value.shape==pretrained[key].shape
    prefixes = dict(scratch=(), vision=visual, state=("state.",))
    copied = [key for key in params if key.startswith(prefixes.get(mode,("",)))]
    params.update({key:pretrained[key] for key in copied})
    net.load_state_dict(params,strict=True)
    if mode=="head":
        for key,p in net.named_parameters():
            p.requires_grad_(key.startswith("head." if k=="bc" else "out."))
    return net,dict(copied=len(copied),tensors=len(params),trainable=sum(
        p.numel() for p in net.parameters() if p.requires_grad))


def save(net, k, desc, stats, rec, target):
    torch.save(dict(kind=k, training=rec, units="rad", split=desc["split_sha256"],
                    stats={k:v.detach().cpu() for k,v in stats.items()},
                    state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()}),target)
    return policy.digest(target)


def zero_stats(stats,cal):
    # Exact affine calibration map of 9r-b, so evaluation needs only physical radians.
    p0,p1 = policy.replay.to_angles(cal,np.array([[0.]*6,[10.]*6]))
    slope = torch.as_tensor((p1-p0)/10,dtype=torch.float32)
    offset = torch.as_tensor(p0,dtype=torch.float32)
    assert torch.all(slope>0)
    s = dict(stats)
    s["mean"] = stats["mean"]*slope.repeat(9)
    s["mean"][:6] += offset
    s["sd"] = stats["sd"]*slope.repeat(9)
    s["action_sd"] = stats["action_sd"]*slope
    return s


@torch.no_grad()
def metrics(net,k,d,rows,stats):
    net.eval()
    tic = perf_counter()
    delta = torch.cat([models.predict(net,k,d,i,stats) for i in rows.split(48)])
    if rows.is_cuda:
        torch.cuda.synchronize()
    latency = 1000*(perf_counter()-tic)/len(rows)
    pred = delta+d["q"][rows]
    err = torch.rad2deg(pred-d["a"][rows])
    valid = d["left"][rows-1]==1+d["left"][rows]
    prev = d["a"][rows[valid]-1,5]
    y = (d["a"][rows[valid],5]-prev)<=-.001
    z = (pred[valid,5]-prev)<=-.001
    tp,fp,tn,fn = [(u&v).sum().item() for u,v in ((y,z),(~y,z),(~y,~z),(y,~z))]
    assert torch.isfinite(err).all()
    return dict(points=len(rows),rmse_deg=err.square().mean().sqrt().item(),mae_deg=err.abs().mean().item(),
                jaw_deg=err[:,5].square().mean().sqrt().item(),ms=latency,
                tp=tp,fp=fp,tn=tn,fn=fn,close_f1=2*tp/max(1,2*tp+fp+fn),false_close=fp/max(1,fp+tn))


def fit(k,mode,net,d,r,seed):
    torch.manual_seed(seed)
    lr = models.CONFIG["video"][k][2]
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
    rng = torch.Generator().manual_seed(seed)
    stream = d["train"][torch.randint(len(d["train"]),(UPDATES,BATCH),generator=rng)]
    aux = r["train"][torch.randint(len(r["train"]),(UPDATES,BATCH//2),generator=rng)]
    net.train()
    curve = []
    for j,(rows,more) in enumerate(zip(stream,aux,strict=True)):
        opt.zero_grad(set_to_none=True)
        sim = models.losses(net,k,d,rows).mean()
        loss = sim
        if mode=="mix":
            # Each domain uses only its own training moments, separate targets and histories.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(30000+j)
                loss = (2*sim+models.losses(net,k,r,more).mean())/3
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        curve.append(dict(kind=k,mode=mode,step=j+1,synthetic=sim.item(),loss=loss.item()))
    return curve


def select(rows,k,group):
    # No Test scores enter selection. Physical pilot remains guarded even for weak candidates.
    options = [r for r in rows if r["kind"]==k and r["mode"] in group]
    return min(options,key=lambda r:(-r["close_f1"],r["false_close"],r["jaw_deg"],r["mode"]))


def main():
    torch.set_num_threads(3)
    d,split = scale.read(5,"cpu")
    r = models.read("video","cpu")
    assert len(r["train"])==23289 and len(r["val"])==2982
    mj,cal,*_ = policy.replay.scene(False)
    info = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                mujoco=mj.__version__,sim=split,real=models.DATA["video"],real_split=models.vf.SPLIT,
                models={},updates=UPDATES,batch=BATCH,seed=SEED,validation_stride=16)
    scores,losses = [],[]
    for k in KINDS:
        net,stats,rec = source(k)
        init = net.state_dict()
        _,base,full = read(k+"_100")
        assert split["train"]==full["train"][:5] and split["validation"]==full["validation"]
        assert all(full["files"][f]==sha for f,sha in split["files"].items())
        info["models"][k]=dict(real=rec,synthetic=base[k][2]["sha256"])
        zstats = zero_stats(stats,cal)
        for mode in ("zero","sim100",*MODES):
            label = k+"_"+mode
            tic = perf_counter()
            if mode in ("zero","sim100"):
                model,s = (net,zstats) if mode=="zero" else base[k][:2]
                meta = dict(copied=len(init),tensors=len(init),trainable=0)
            else:
                model,meta = initialize(k,mode,init,SEED)
                losses.extend(fit(k,mode,model,d,r,SEED))
                s = d["stats"]
            elapsed = perf_counter()-tic
            score = metrics(model,k,d,d["val"][::16],s)
            row = dict(kind=k,mode=mode,fit_s=elapsed,**meta,**score)
            row["sha256"] = save(model,k,split,s,row,h.OUT/(label+".pt")) if mode in MODES else (
                rec["sha256"] if mode=="zero" else base[k][2]["sha256"])
            scores.append(row)
            print(label,round(elapsed,2),score,flush=True)
            h.write("pilot.csv",scores)
            if losses:
                h.write("curve.csv",losses)
    info["selected"] = {k:select(scores,k,MODES[1:]) for k in KINDS}
    (h.OUT/"pilot.json").write_text(json.dumps(info,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
