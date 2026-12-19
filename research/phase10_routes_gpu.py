"""Offline D5 training from the existing strict 9n demonstrations. Manual Kaggle only."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm
import phase09_scale as split
from phase10_routes_diffusion import STEPS, SEEDS, WIDTH, SCHEDULE, network, draw, loss, encode, target, decision_frame

UPDATES, BATCH, SAVE = 800,32,100
ROOT = Path("/kaggle/working/routes_ddim")


def write(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data,tmp)
    tmp.replace(path)


def samples(card):
    train = split.pick(split.files("train_a")+split.files("train_b"),100)
    val = sorted(split.files("validation"),key=lambda r:int(r["seed"]))
    rows = train+val
    assert len(train)==100 and len(val)==13
    assert len({r["poses"] for r in rows})==len({r["seed"] for r in rows})==len(rows)
    desc = {k:[int(r["seed"]) for r in rs] for k,rs in (("train",train),("validation",val))}
    desc["files"] = {r["file"]:r["sha256"] for r in rows}
    assert sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()==card["source"]
    assert desc["train"]==card["train"] and desc["validation"]==card["validation"]
    data, windows = [], []
    for row in tqdm(rows,desc="9n 시연 해시와 운반 구간",unit="demo"):
        path = row["path"]
        assert all(int(row[k]) for k in ("strict","home","physical","accepted"))
        assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path,allow_pickle=False) as f:
            u = f["action"]
            assert np.array_equal(f["subcommands"][:,-1],u)
            assert np.allclose(f["timestamp"],np.arange(len(u))*.0333334,atol=1e-8,rtol=0)
            i = decision_frame(u)
            y = target(u,i)
            x = encode(f["q"][i],f["v"][i],u[i-1],f["rgb"][i])
            data.append((x,y))
            windows.append([int(row["seed"]),int(i)])
    x,y = [torch.tensor(np.stack(a),dtype=torch.float32) for a in zip(*data)]
    stats = dict(xm=x[:100].mean(0), xs=x[:100].std(0).clamp_min(.0001),
                 ym=y[:100].mean(0), ys=y[:100].std(0).clamp_min(.0001))
    desc.update(windows=windows,torch_version=str(torch.__version__),numpy_version=str(np.__version__),
                updates=UPDATES,batch=BATCH,seeds=SEEDS,steps=STEPS,schedule=SCHEDULE)
    (ROOT/"windows.json").write_text(json.dumps(desc,indent=2))
    return (x-stats["xm"])/stats["xs"],(y-stats["ym"])/stats["ys"],stats


class Fit:
    def __init__(self,seed,gpu,inputs,signature):
        self.seed,self.gpu,self.signature = seed,gpu,signature
        self.device = torch.device("cuda",gpu)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(gpu)
        self.net = network().to(self.device)
        self.optim = torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.0001)
        x,y,self.stats = inputs
        self.x,self.y = x.to(self.device),y.to(self.device)
        self.step,self.curve,self.wall = 0,[],0.
        self.path = ROOT/f"route_{seed}.pt"
        if self.path.exists():
            item = self.reload()
            self.net.load_state_dict(item["net"],strict=True)
            self.optim.load_state_dict(item["optim"])
            self.step,self.curve,self.wall = item["step"],item["curve"],item["seconds"]
            print(self.path.name,"재개",self.step)
        self.start = perf_counter()

    def reload(self):
        item = torch.load(self.path,map_location="cpu",weights_only=True)
        assert item["signature"]==self.signature and item["seed"]==self.seed
        assert 0<item["step"]<=UPDATES and item["step"]%SAVE==0
        return item

    def rng(self,seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def update(self):
        torch.cuda.set_device(self.device)
        self.step += 1
        rng = self.rng(100000*self.seed+self.step)
        indices = torch.randint(100,(BATCH,),generator=rng,device=self.device)
        self.optim.zero_grad(set_to_none=True)
        value = loss(self.net,self.x[indices],self.y[indices],rng)
        value.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.optim.step()
        self.loss = value.detach()

    @torch.no_grad()
    def checkpoint(self):
        x,y = self.x[100:],self.y[100:]
        valid = float(loss(self.net,x,y,self.rng(971)))
        start = perf_counter()
        guesses = draw(self.net,x,self.rng(193))
        torch.cuda.synchronize(self.device)
        ms = 1000*(perf_counter()-start)
        center,scale = self.stats["ym"].to(self.device),self.stats["ys"].to(self.device)
        delta = torch.rad2deg((guesses-y[:,None,:])*scale)
        err = delta.square().mean(2)
        row = dict(step=self.step,train=float(self.loss),validation=valid,
            first_deg=float(err[:,0].mean().sqrt()),oracle8_deg=float(err.min(1).values.mean().sqrt()),
            mean_path_deg=float(torch.rad2deg(y*scale).square().mean().sqrt()),draw_batch_ms=ms,
            gpu=self.gpu,peak_mib=torch.cuda.max_memory_allocated(self.gpu)/2**20)
        assert np.isfinite(list(row.values())).all()
        self.curve.append(row)
        write(self.path,dict(seed=self.seed,step=self.step,signature=self.signature,
            optim=self.optim.state_dict(),net=self.net.state_dict(),stats=self.stats,curve=self.curve,
            seconds=self.wall+perf_counter()-self.start))
        if self.step==UPDATES:
            np.savez_compressed(ROOT/f"validation_{self.seed}.npz",delta=(guesses*scale+center).cpu().numpy())

    @torch.no_grad()
    def verify(self):
        item = self.reload()
        assert item["step"]==UPDATES
        check = network().to(self.device)
        check.load_state_dict(item["net"],strict=True)
        ref = draw(check,self.x[100:],self.rng(193))
        values = (ref*self.stats["ys"].to(self.device)+self.stats["ym"].to(self.device)).cpu().numpy()
        dest = ROOT/f"validation_{self.seed}.npz"
        if not dest.exists():
            np.savez_compressed(dest,delta=values)
        with np.load(dest,allow_pickle=False) as f:
            np.testing.assert_allclose(f["delta"],values,atol=1e-5)
        return dict(seed=self.seed,gpu=self.gpu,curve=item["curve"],seconds=item["seconds"],
                    sha256=sha256(self.path.read_bytes()).hexdigest())


def show_training(card,gpu_status):
    assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(k) for k in range(2))
    ROOT.mkdir(exist_ok=True,parents=True)
    print("Diffusion Planner · Train 100 / Validation 13 · 시드 4개 · 800 step · batch 32")
    print(gpu_status())
    start = perf_counter()
    inputs = samples(card)
    key = sha256((ROOT/"windows.json").read_bytes()+Path(__file__).read_bytes()+
                  Path(__file__).with_name("phase10_routes_diffusion.py").read_bytes()).hexdigest()
    records = []
    with tqdm(total=UPDATES*len(SEEDS),desc="전체 학습",unit="step",dynamic_ncols=True) as total:
        for j in range(0,len(SEEDS),2):
            jobs = [Fit(seed,k,inputs,key) for k,seed in enumerate(SEEDS[j:j+2])]
            total.update(sum(job.step for job in jobs))
            while any(job.step<UPDATES for job in jobs):
                for job in jobs:
                    if job.step==UPDATES:
                        continue
                    job.update()
                    if job.step%SAVE==0:
                        job.checkpoint()
                        row = job.curve[-1]
                        total.write(f"GPU {job.gpu} seed {job.seed} step {job.step}/{UPDATES} "
                                    f"Train {row['train']:.4f} Val {row['validation']:.4f} "
                                    f"RMSE {row['first_deg']:.3f}° · {gpu_status()}")
                    if job.step%10==0:
                        total.set_postfix_str(f"T4 {job.gpu} seed {job.seed} epoch {job.step*BATCH/100:.1f}/256 "
                                              f"step {job.step}/800 loss {float(job.loss):.4f}",refresh=False)
                    total.update()
            records.extend(job.verify() for job in jobs)
    assert len(list(ROOT.glob("route_*.pt")))==len(records)==4
    assert {r["gpu"] for r in records}=={0,1} and all(r["curve"][-1]["peak_mib"]>0 for r in records)
    (ROOT/"results.json").write_text(json.dumps(dict(seconds=perf_counter()-start,models=records),
                                               indent=2,allow_nan=False))
    print("Verified checkpoints 4/4 ·",ROOT)
