"""Phase 8c, Kaggle only. Matched residual activations and frozen SiLU replay without Test."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import phase08_diffusion_gpu as base
from phase08_diffusion_gpu import dp, vf

OUT = Path("/kaggle/working/activation_check")
RUN = "267aa898c13e1c68f81419f0420d059756b068c730859bbfff918efbe12fd23f"
MODEL = "history"
EPOCHS = (7,14,10)
ACTIVATIONS = {"silu":nn.SiLU,"relu":nn.ReLU,"gelu":nn.GELU,"mish":nn.Mish}
PROBE = 861


class Residual(nn.Module):
    """Reuse all four parameterized submodules exactly, including their registration order."""
    def __init__(self,block,kind):
        super().__init__()
        self.affine,self.conv,self.norm,self.out = block.affine,block.conv,block.norm,block.out
        self.activation = ACTIVATIONS[kind]()

    def forward(self,x,cond):
        scale,bias = self.affine(cond).unsqueeze(-1).chunk(2,dim=1)
        y = self.norm(self.conv(x))*(1+scale)+bias
        return x+self.out(self.activation(y))


def make(kind,seed):
    torch.manual_seed(seed)
    net = dp.Diffusion(MODEL)
    net.blocks = nn.ModuleList(Residual(b,kind) for b in net.blocks)
    assert len(net.blocks)==4 and net.k==8 and net.width==54 and not net.visual
    assert isinstance(net.state[1],nn.SiLU) and isinstance(net.time[1],nn.SiLU)
    return net


def fingerprint(net):
    digest = hashlib.sha256()
    for name,tensor in net.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare(device):
    src, = dp.chunks.INPUT.rglob("diffusion_gpu.json")
    audit, = dp.chunks.INPUT.rglob("diffusion_check.json")
    assert vf.digest(src)==RUN and vf.digest(audit)==base.CHECK
    run,check = json.loads(src.read_text()),json.loads(audit.read_text())
    assert run["source_sha256"]==vf.digest(Path(base.__file__))
    assert run["check_sha256"]==base.CHECK and run["split_sha256"]==vf.SPLIT
    assert run["candidate"]==min(run["val_means"],key=run["val_means"].get)==MODEL
    assert run["configs"][MODEL]==[8,8,False] and run["primary_steps"]==8
    assert run["seeds"]==list(base.SEEDS) and run["draws"]==list(base.DRAWS)
    for module,key in [(dp,"source"),(dp.act,"act"),(dp.act.bc,"bc"),(vf,"encoder")]:
        assert vf.digest(Path(module.__file__))==check[key+"_sha256"]
    d = dp.data(device)
    assert d["report"]["counts"]==run["counts"]
    draws = torch.stack([torch.randn(len(d["x"]),16,6,generator=torch.Generator().manual_seed(s))
                         for s in base.DRAWS])
    d.update(noise=draws.to(device),ab=dp.schedule(device),visual=False)
    return d,src,run


def restore(src,seed,epoch,d):
    ck = torch.load(src.with_name(f"{MODEL}_{seed}.pt"),map_location="cpu",weights_only=True)
    assert (ck["config"],ck["seed"],ck["epoch"],ck["steps"])==(MODEL,seed,epoch,8)
    assert ck["check_sha256"]==base.CHECK and ck["split_sha256"]==vf.SPLIT
    for key,value in d["stats"].items():
        torch.testing.assert_close(ck["stats"][key],value.cpu(),atol=1e-6,rtol=1e-5)
    net = make("silu",seed)
    net.load_state_dict(ck["state_dict"],strict=True)
    return net.to(d["x"].device).eval()


def probe(net,d):
    """Same 128 Train anchors and t/epsilon for every checkpoint. Never call optimizer.step."""
    device = d["x"].device
    g = torch.Generator().manual_seed(PROBE)
    train = torch.from_numpy(np.flatnonzero(d["train_cpu"]))
    idx = train[torch.randperm(len(train),generator=g)[:128]].to(device)
    t = torch.randint(1,dp.T+1,(len(idx),),generator=g).to(device)
    eps = torch.randn(len(idx),net.k,6,generator=g).to(device)
    saved = []
    handles = [b.activation.register_forward_hook(lambda m,x,y:saved.append((x[0],y))) for b in net.blocks]
    try:
        loss = dp.losses(net,d,idx,net.k,t,eps).mean()
    finally:
        for handle in handles:
            handle.remove()
    assert len(saved)==4 and torch.isfinite(loss)
    grads = torch.autograd.grad(loss,[v for pair in saved for v in pair])
    blocks = []
    for i,((pre,post),block) in enumerate(zip(saved,net.blocks,strict=True)):
        gz,gy = grads[2*i:2*i+2]
        x = pre.detach().requires_grad_(True)
        deriv, = torch.autograd.grad(block.activation(x).sum(),x)
        assert torch.isfinite(gz).all() and torch.isfinite(gy).all()
        torch.testing.assert_close(gz,gy*deriv,rtol=1e-4,atol=1e-8)
        blocks.append(dict(grad_pre_rms=gz.square().mean().sqrt().item(),
                           grad_post_rms=gy.square().mean().sqrt().item(),
                           near_zero_slope=(deriv.abs()<1e-3).float().mean().item(),
                           negative_input=(pre.detach()<0).float().mean().item()))
    return dict(noise_mse=loss.item(),blocks=blocks)


@torch.no_grad()
def replay(net,d):
    """Matched 8-step Validation draws. One prediction per draw, never select the best noise."""
    rows = (~d["train"]).nonzero().flatten()
    pred = []
    for j in range(len(base.DRAWS)):
        batches = [net.sample(d["x"][r],None,d["noise"][j,r],8) for r in rows.split(base.BATCH)]
        pred.append((torch.cat(batches)*d["sd"]+d["mu"]).cpu().double().numpy())
    scores = [dp.measure(p,d) for p in pred]
    valid = d["mask"][~d["train_cpu"],:6]
    diff = (np.stack(pred)[:,:,:6]-d["truth"][~d["train_cpu"],:6])[:,valid,:]
    joint = np.sqrt(np.mean(diff**2,axis=1))
    mean_mse = float(np.mean(diff.mean(axis=0)**2))
    variance = float(np.mean(diff.var(axis=0)))
    assert np.isclose(mean_mse+variance,np.mean([s["rmse"]**2 for s in scores]),atol=1e-10)
    return dict(draw_rmse=[s["rmse"] for s in scores],joint_rmse=joint.mean(0).tolist(),
                joint_raw_rmse=(joint.mean(0)*d["stats"]["action_sd"].numpy()).tolist(),
                mean_prediction_mse=mean_mse,draw_variance=variance)


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    d,src,run = prepare(torch.device("cpu"))
    records = {}
    for seed,epoch in zip(base.SEEDS,EPOCHS,strict=True):
        old = run["runs"][f"{MODEL}_{seed}"]
        assert epoch==old["best_epoch"]
        torch.manual_seed(seed)
        original = dp.Diffusion(MODEL).eval()
        initial = fingerprint(original)
        idx = d["train"].nonzero().flatten()[:4]
        x,eps = d["x"][idx],d["noise"][0,idx,:8]
        initial_checks = {}
        for kind in ACTIVATIONS:
            net = make(kind,seed).eval()
            assert fingerprint(net)==initial
            assert list(original.state_dict())==list(net.state_dict())
            assert sum(p.numel() for p in net.parameters())==199558
            output = net.sample(x,None,eps,8)
            assert output.shape==(4,8,6) and torch.isfinite(output).all()
            if kind=="silu":
                torch.testing.assert_close(output,original.sample(x,None,eps,8),rtol=0,atol=0)
            initial_checks[kind] = probe(net,d)
        net = restore(src,seed,epoch,d)
        stats = replay(net,d)
        ref = old["curve"][epoch-1]["validation"]["draw_rmse"]
        gap = max(abs(a-b) for a,b in zip(ref,stats["draw_rmse"],strict=True))
        print("SiLU replay",seed,epoch,stats["draw_rmse"],gap,flush=True)
        assert gap<1e-4
        records[str(seed)] = dict(initial_sha256=initial,initial=initial_checks,best_epoch=epoch,
                                  max_gap=gap,checkpoint_probe=probe(net,d),validation=stats)
    report = dict(source_sha256=vf.digest(Path(__file__)),baseline_sha256=RUN,split_sha256=vf.SPLIT,
                  model=MODEL,activations=list(ACTIVATIONS),parameters=199558,probe_seed=PROBE,
                  probe_rows=128,draws=base.DRAWS,steps=8,results=records,torch=str(torch.__version__),
                  numpy=np.__version__,seconds=perf_counter()-start)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"activation_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("No training, no Test",report["seconds"],flush=True)


if __name__=="__main__":
    main()
