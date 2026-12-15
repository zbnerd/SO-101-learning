"""Phase 8. Conditional noise prediction on native-rate command residuals, Kaggle only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import phase07_act as act
from phase07_act import chunks, vf

OUT = Path("/kaggle/working/diffusion_check")
ACT_RUN = "f3a9bfec153276a41a7062af8c3117bdc539a50ce7440c00d5904b024d7df187"
# Future commands, number of past 30 Hz states, use both current camera images.
CONFIGS = {"history": (8,8,False), "current_rgb": (8,0,True),
           "rgb8": (8,8,True), "rgb16": (16,8,True)}
T, STEPS = 32, (4,8,16)


def data(device):
    path, = chunks.INPUT.rglob("act_gpu.json")
    assert vf.digest(path)==ACT_RUN
    result = json.loads(path.read_text())
    assert result["candidate"]=="no_cvae" and result["split_sha256"]==vf.SPLIT
    assert result["chunks_sha256"]==act.CHUNKS
    d = act.data(device)
    assert d["report"]["counts"]==result["counts"]
    tr = d["train"]
    # Each native command contributes once to scaling, irrespective of prediction horizon.
    y = d["target"][tr,:6][d["valid"][tr,:6]]
    assert y.shape==(22881,6)
    sd,mu = torch.std_mean(y,dim=0,correction=0)
    assert torch.all(sd>0)
    d.update(mu=mu,sd=sd,act_val=result["val_means"]["no_cvae"],
             truth=d["target"].cpu().double().numpy(),mask=d["valid"].cpu().numpy(),
             train_cpu=tr.cpu().numpy())
    d["stats"].update(diff_mean=mu.cpu(),diff_sd=sd.cpu())
    return d


def schedule(device):
    # The final signal variance is small and nonzero. Sampling starts with unit Gaussian noise.
    angles = torch.arange(T+1,device=device,dtype=torch.float64)*(torch.pi/(2*(T+1)))
    return angles.cos().square().float()


def forward_noise(clean,eps,a):
    return a.sqrt()*clean+(1-a).sqrt()*eps


def reverse(noisy,eps,a,prev):
    clean = (noisy-(1-a).sqrt()*eps)/a.sqrt()
    return forward_noise(clean,eps,prev)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(128,128)
        self.conv = nn.Conv1d(64,64,3,padding=1)
        self.norm = nn.GroupNorm(8,64)
        self.out = nn.Conv1d(64,64,3,padding=1)

    def forward(self,x,cond):
        scale,bias = self.affine(cond).unsqueeze(-1).chunk(2,dim=1)
        y = self.norm(self.conv(x))*(1+scale)+bias
        return x+self.out(nn.functional.silu(y))


class Diffusion(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.k,h,self.visual = CONFIGS[name]
        self.width = 6*(1+h)
        self.state = nn.Sequential(nn.Linear(self.width,64),nn.SiLU())
        if self.visual:
            self.encoder = vf.VisualProbe("cnn","both").encoder
        self.context = nn.Linear(192 if self.visual else 64,128)
        self.time = nn.Sequential(nn.Embedding(T+1,128),nn.SiLU(),nn.Linear(128,128))
        self.input = nn.Conv1d(6,64,3,padding=1)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.out = nn.Conv1d(64,6,1)
        self.register_buffer("ab",schedule("cpu"))

    def condition(self,x,images):
        obs = self.state(x[:,:self.width])
        if self.visual:
            features = self.encoder(images.flatten(0,1)).reshape(len(x),128)
            obs = torch.cat([obs,features],dim=1)
        return self.context(obs)

    def noise(self,context,y,t):
        cond = context+self.time(t)
        h = self.input(y.transpose(1,2))
        for block in self.blocks:
            h = block(h,cond)
        # The first term is a Gaussian reference. Learn the conditional correction in epsilon MSE.
        a = self.ab[t,None,None]
        return (1-a).sqrt()*y + a.sqrt()*self.out(h).transpose(1,2)

    def forward(self,x,images,y,t):
        return self.noise(self.condition(x,images),y,t)

    @torch.no_grad()
    def sample(self,x,images,initial,steps):
        assert not self.training and steps in STEPS and T%steps==0
        context = self.condition(x,images)
        stride = T//steps
        y = initial[:,:self.k]
        for i in range(T,0,-stride):
            t = torch.full((len(x),),i,device=x.device,dtype=torch.long)
            y = reverse(y,self.noise(context,y,t),self.ab[i],self.ab[i-stride])
        return y


def losses(net,d,idx,k,t,eps):
    mask = d["valid"][idx,:k,None]
    clean = ((d["target"][idx,:k]-d["mu"])/d["sd"]).masked_fill(~mask,0)
    noisy = forward_noise(clean,eps,d["ab"][t,None,None])
    pred = net(d["x"][idx],d["images"][idx] if d["visual"] else None,noisy,t)
    se = (pred-eps).square().masked_fill(~mask,0)
    return se.sum((1,2))/(6*mask.sum((1,2)))


def measure(pred,d,train=False,horizon=6):
    # Same absolute command times as Phase 7, grouped in non-overlapping 6- or 12-slot blocks.
    select = d["train_cpu"]==train
    assert len(pred)==int(select.sum()) and pred.shape[1]>=horizon and horizon in (6,12)
    ep,frame = d["ep"][select],d["frame"][select]
    use = (frame-12)%horizon==0
    valid = d["mask"][select][use,:horizon]
    err = (pred[use,:horizon]-d["truth"][select][use,:horizon])
    z = err[valid]
    assert len(z)==(22881 if train else 2922) and np.isfinite(z).all()
    def rmse(x):
        return float(np.sqrt(np.mean(x**2)))
    per = [rmse(err[ep[use]==e][valid[ep[use]==e]]) for e in np.unique(ep)]
    return dict(rmse=rmse(z),mae=float(np.abs(z).mean()),arm_rmse=rmse(z[:,:5]),
                gripper_rmse=rmse(z[:,5]),macro_rmse=float(np.mean(per)),episode_rmse=per,
                step_rmse=[rmse(err[valid[:,j],j]) for j in range(horizon)])


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(43)
    d = data(torch.device("cpu"))
    ab = d["ab"] = schedule("cpu")
    assert ab[0]==1 and torch.all(ab[:-1]>ab[1:]) and ab[-1]>0
    idx = torch.cat([d["train"].nonzero().flatten()[:2],
                     (d["train"] & ~d["valid"][:,6]).nonzero().flatten()[:2]])
    assert d["valid"][idx].sum(1).tolist()==[16,16,6,1]
    t = torch.tensor([1,8,16,T])
    eps = torch.randn(4,16,6)
    a = ab[t,None,None]
    y = d["target"][idx]
    reconstructed = reverse(forward_noise(y,eps,a),eps,a,ab[0])
    gap = float((reconstructed-y).abs().max())
    assert gap<1e-5
    # Compare to the independent six-slot scorer. Test timestamps are not used.
    tr = d["train_cpu"]
    pred = np.zeros_like(d["truth"][tr])
    ref = chunks.measure(pred,d["truth"][tr],d["mask"][tr],d["origin"][tr],d["ep"][tr],d["frame"][tr])
    score = measure(pred,d,True)
    assert abs(ref["rmse"]-score["rmse"])<1e-10
    # Use absolute time keys to check that 12-slot execution covers exactly the same commands.
    def keys(h):
        keep = tr & ((d["frame"]-12)%h==0)
        i,j = np.nonzero(d["mask"][keep,:h])
        return np.column_stack([d["ep"][keep][i],d["frame"][keep][i]+j])
    assert np.array_equal(keys(6),keys(12))
    # Add a fixed error to each target solely to test indexing and normalization.
    assert abs(measure(d["truth"][tr]+1,d,True,12)["rmse"]-1)<1e-10
    records = {}
    for name,(k,_,visual) in CONFIGS.items():
        net = Diffusion(name)
        d["visual"] = visual
        loss = losses(net,d,idx,k,t,eps[:,:k])
        changed = dict(d,target=d["target"].masked_fill(~d["valid"].unsqueeze(-1),1000.0))
        check = losses(net,changed,idx,k,t,eps[:,:k])
        torch.testing.assert_close(loss,check,rtol=0,atol=0)
        loss.mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        net.eval()
        x,im = d["x"][idx],d["images"][idx] if visual else None
        for steps in STEPS:
            pred = net.sample(x,im,eps,steps)
            assert pred.shape==(4,k,6) and torch.isfinite(pred).all()
            torch.testing.assert_close(pred,net.sample(x,im,eps,steps))
        records[name]=dict(parameters=sum(p.numel() for p in net.parameters()),shape=list(pred.shape),
                           masked_loss_gap=float((loss-check).detach().abs().max()))
    report=dict(source_sha256=vf.digest(Path(__file__)),act_sha256=vf.digest(Path(act.__file__)),
                bc_sha256=vf.digest(Path(act.bc.__file__)),encoder_sha256=vf.digest(Path(vf.__file__)),
                act_run_sha256=ACT_RUN,split_sha256=vf.SPLIT,chunks_sha256=act.CHUNKS,
                configs=CONFIGS,models=records,steps=STEPS,training_steps=T,alpha_last=ab[-1].item(),
                valid_steps=d["mask"][idx.numpy()].sum(1).tolist(),inverse_max_abs=gap,
                commands=len(keys(6)),mean=d["mu"].tolist(),sd=d["sd"].tolist(),
                torch=str(torch.__version__),numpy=np.__version__,seconds=perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"diffusion_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
