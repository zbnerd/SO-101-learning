"""8d. Verify the frozen GELU checkpoints and optimizer equations on Kaggle CPU."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase08_activation as ac
from phase08_activation import base, dp, vf

OUT = Path("/kaggle/working/optimization_check")
ACTIVATION_RUN = "e4a61a7ac0176f5f8e9752497d916cd789d0c5b17229cd86e6bae231d99b1f2c"
KIND = "gelu"
EPOCHS = (7,14,10)
RATES = {"adamw_5e-4":0.0005, "adamw_1e-4":0.0001, "adamw_1e-3":0.001}
REFERENCE = "adamw_5e-4"
ALTERNATIVES = ("adam","rmsprop")
EPS = 1e-8
BETAS = (0.9,0.999)
ALPHA = 0.99


def optimizer(name,params,lr):
    kwargs = dict(lr=lr,weight_decay=base.WD,eps=EPS)
    if name=="adamw":
        return torch.optim.AdamW(params,betas=BETAS,**kwargs)
    if name=="adam":
        return torch.optim.Adam(params,betas=BETAS,decoupled_weight_decay=False,**kwargs)
    if name=="rmsprop":
        return torch.optim.RMSprop(params,alpha=ALPHA,momentum=0.0,centered=False,**kwargs)
    raise ValueError(name)


def verify_updates(name,lr):
    # Float64 toy parameters only. No SO-101 model is updated in this check.
    w = torch.tensor([1.0,-0.5,0.25],dtype=torch.float64)
    p = torch.nn.Parameter(w.clone())
    opt = optimizer(name,[p],lr)
    m,v = torch.zeros_like(w),torch.zeros_like(w)
    errors,delta = [],[]
    for step,grad in enumerate(([.02,-.04,0.0],[-.01,.03,0.0]),1):
        g = torch.tensor(grad,dtype=w.dtype)
        before = p.detach().clone()
        p.grad = g.clone()
        opt.step()
        if name=="adamw":
            w = (1-lr*base.WD)*w
        else:
            g = g+base.WD*w
        if name=="rmsprop":
            v = ALPHA*v+(1-ALPHA)*g.square()
            w = w-lr*g/(v.sqrt()+EPS)
        else:
            m = BETAS[0]*m+(1-BETAS[0])*g
            v = BETAS[1]*v+(1-BETAS[1])*g.square()
            w = w-lr*(m/(1-BETAS[0]**step))/((v/(1-BETAS[1]**step)).sqrt()+EPS)
        errors.append(float((p.detach()-w).abs().max()))
        delta.append((p.detach()-before).tolist())
    assert max(errors)<1e-12
    return dict(max_abs=max(errors),deltas=delta)


def data(device):
    src, = dp.chunks.INPUT.rglob("activation_gpu.json")
    check, = dp.chunks.INPUT.rglob("activation_check.json")
    assert vf.digest(src)==ACTIVATION_RUN
    run = json.loads(src.read_text())
    assert vf.digest(check)==run["check_sha256"]
    audit = json.loads(check.read_text())
    assert audit["source_sha256"]==vf.digest(Path(ac.__file__))
    assert run["candidate"]==min(run["val_means"],key=run["val_means"].get)==KIND
    assert run["model"]==ac.MODEL and run["baseline_sha256"]==ac.RUN
    assert run["split_sha256"]==vf.SPLIT and run["parameters"]==199558
    assert run["seeds"]==list(base.SEEDS) and run["draws"]==list(base.DRAWS)
    assert run["lr"]==RATES[REFERENCE]==base.LR and run["weight_decay"]==base.WD
    assert (run["batch"],run["steps"],run["epochs"],run["patience"],run["clip"])==(
        base.BATCH,base.PRIMARY_STEPS,base.EPOCHS,base.PATIENCE,1.0)
    d,_,old = ac.prepare(device)
    assert old["counts"]==run["counts"]
    for seed,epoch in zip(base.SEEDS,EPOCHS,strict=True):
        r = run["runs"][f"{KIND}_{seed}"]
        assert r["best_epoch"]==epoch and not r["reused"]
        assert r["initial_sha256"]==audit["results"][str(seed)]["initial_sha256"]
        assert ac.fingerprint(ac.make(KIND,seed))==r["initial_sha256"]
    return d,src,run


def load_net(path,seed,epoch,d,check_sha):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    assert (ck["activation"],ck["config"],ck["seed"],ck["epoch"])==(KIND,ac.MODEL,seed,epoch)
    assert ck["steps"]==base.PRIMARY_STEPS and ck["split_sha256"]==vf.SPLIT
    assert ck["check_sha256"]==check_sha
    for key,value in d["stats"].items():
        torch.testing.assert_close(ck["stats"][key],value.cpu(),atol=1e-6,rtol=1e-5)
    net = ac.make(KIND,seed)
    net.load_state_dict(ck["state_dict"],strict=True)
    return net.to(d["x"].device).eval()


def replay(net,d,record):
    stats = ac.replay(net,d)
    expected = record["curve"][record["best_epoch"]-1]["validation"]["draw_rmse"]
    gap = max(abs(a-b) for a,b in zip(stats["draw_rmse"],expected,strict=True))
    assert np.isfinite(gap) and gap<1e-4
    return dict(max_gap=gap,validation=stats)


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    d,src,run = data(torch.device("cpu"))
    updates = {name:{str(lr):verify_updates(name,lr) for lr in RATES.values()}
               for name in ("adamw",*ALTERNATIVES)}
    checks = {}
    for seed,epoch in zip(base.SEEDS,EPOCHS,strict=True):
        key = f"{KIND}_{seed}"
        net = load_net(src.with_name(key+".pt"),seed,epoch,d,run["check_sha256"])
        checks[key] = replay(net,d,run["runs"][key])
        print(key,"Validation gap",checks[key]["max_gap"],flush=True)
    result = dict(source_sha256=vf.digest(Path(__file__)),activation_sha256=ACTIVATION_RUN,
                  split_sha256=vf.SPLIT,activation=KIND,epochs=EPOCHS,seeds=base.SEEDS,
                  draws=base.DRAWS,rates=RATES,weight_decay=base.WD,eps=EPS,betas=BETAS,alpha=ALPHA,
                  updates=updates,reproduction=checks,torch=str(torch.__version__),numpy=np.__version__,
                  seconds=perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"optimization_check.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Checked 3 checkpoints and 9 two-step optimizer examples. No training or Test.",flush=True)


if __name__=="__main__":
    main()
