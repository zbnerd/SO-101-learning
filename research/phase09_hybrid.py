"""Kaggle 9b. Blend simultaneous BC and frozen diffusion commands on Validation only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_diffusion_replay as replay
from phase09_diffusion_replay import models, study, vf

REPLAY = "cc0bb79255304f721bace3727ca8bd01a26c211ca2c0a630b4e1f1303395f1bd"
GRID = (0.,.05,.10,.20,.30,.40,.50,.75,1.)
KIND = "video"
EPOCH = 29


def diffusion(d):
    study.verify_inputs()
    check, = models.INPUT.rglob("diffusion_replay.json")
    assert vf.digest(check)==REPLAY
    audit = json.loads(check.read_text())
    assert audit["source_sha256"]==vf.digest(Path(replay.__file__))
    path, = models.INPUT.rglob("epochs.json")
    assert vf.digest(path)==replay.RUN==audit["run_sha256"]
    run = json.loads(path.read_text())
    assert run["source_sha256"]==vf.digest(Path(study.__file__))
    assert run["best_by_cap"]["30"]==EPOCH and run["draws"]==list(study.DRAWS)
    record = run["scores"][str(EPOCH)]
    assert audit["results"][str(EPOCH)]["checkpoint_sha256"]==record["checkpoint_sha256"]
    ck = path.with_name(f"epoch_{EPOCH:02}.pt")
    net = replay.load(ck,d,EPOCH,record).to(d["x"].device)
    return net.requires_grad_(False).eval(),record


def mix(bc,dp,alpha):
    """Interpolate predictions in native units before computing any target-dependent metric."""
    if not 0<=alpha<=1:
        raise ValueError("Weight outside the convex interval")
    return (1-alpha)*bc+alpha*dp


@torch.no_grad()
def command(bc,stats,dp,d,idx,alpha,noise):
    # Each branch uses its own Train normalization and the same current 30 Hz observation.
    q = d["q"][idx]
    if alpha==0:
        return q+models.predict(bc,"bc",d,idx,stats)
    pred = models.predict(dp,"diffusion",d,idx,d["stats"],noise)
    if alpha==1:
        return q+pred
    return q+mix(models.predict(bc,"bc",d,idx,stats),pred,alpha)


def metrics(z,episodes):
    sq = np.square(z)
    frame = sq.mean(1)
    return dict(rmse=float(np.sqrt(frame.mean())),mae=float(np.abs(z).mean()),
                arm=float(np.sqrt(sq[:,:5].mean())),gripper=float(np.sqrt(sq[:,5].mean())),
                joint=np.sqrt(sq.mean(0)).tolist(),
                episode=[float(np.sqrt(frame[episodes==ep].mean())) for ep in np.unique(episodes)])


def assess(bc,draws,truth,sd,episodes):
    assert bc.shape==truth.shape==(2982,6) and len(np.unique(episodes))==5
    assert len(draws)==3 and all(p.shape==bc.shape for p in draws)
    assert np.all(sd>0)
    table,errors = [],[]
    for alpha in GRID:
        err = np.stack([(mix(bc,p,alpha)-truth)/sd for p in draws])
        assert np.isfinite(err).all()
        values = [metrics(z,episodes) for z in err]
        mean = {k:np.mean([v[k] for v in values],axis=0).tolist() for k in values[0]}
        table.append(dict(alpha=alpha,mean=mean,draws=values))
        errors.append(err[0])
    # 803 selects the coefficient. Draws 804 and 805 never enter the selector.
    def select(indices):
        return min(indices,key=lambda j:table[j]["draws"][0]["rmse"])
    winner = select(range(len(GRID)))
    interior = select(range(1,len(GRID)-1))
    # Only weight selection is held out. Checkpoint choices used all five episodes.
    held = np.empty_like(errors[0])
    folds = []
    for ep in np.unique(episodes):
        test = episodes==ep
        j = min(range(len(GRID)),key=lambda k:np.square(errors[k][~test]).mean())
        held[test] = errors[j][test]
        folds.append(GRID[j])
    b,e = errors[0],errors[-1]
    return dict(grid=table,selected=GRID[winner],best_interior=GRID[interior],
                leave_one_episode_out=dict(weights=folds,metrics=metrics(held,episodes)),
                cross_product=float(np.mean(b*e)),bc_mse=float(np.mean(b*b)),
                diffusion_mse=float(np.mean(e*e)))


@torch.no_grad()
def evaluate(bc,stats,dp,reference,d):
    start = perf_counter()
    bc.eval()
    device = d["x"].device
    rows = d["val"]
    assert not d["tr"][rows.cpu().numpy()].any()
    episodes = d["ep"][rows.cpu().numpy()]
    truth = (d["a"][rows]-d["q"][rows]).double().cpu().numpy()
    sd = d["stats"]["action_sd"].double().cpu().numpy()
    batches = rows.split(64)
    b = torch.cat([models.predict(bc,"bc",d,i,stats) for i in batches])
    draws = []
    for seed in study.DRAWS:
        noise = torch.randn(len(d["x"]),8,6,generator=torch.Generator().manual_seed(seed)).to(device)
        pred = torch.cat([models.predict(dp,"diffusion",d,i,d["stats"],noise[i]) for i in batches])
        if seed==models.NOISE:
            torch.testing.assert_close(mix(b,pred,0.),b,rtol=0,atol=0)
            torch.testing.assert_close(mix(b,pred,1.),pred,rtol=0,atol=0)
            idx = batches[0]
            out = command(bc,stats,dp,d,idx,.25,noise[idx])
            torch.testing.assert_close(out,d["q"][idx]+mix(b[:len(idx)],pred[:len(idx)],.25))
        draws.append(pred.double().cpu().numpy())
    result = assess(b.double().cpu().numpy(),draws,truth,sd,episodes)
    gaps = [abs(a["rmse"]-b["rmse"]) for a,b in zip(result["grid"][-1]["draws"],
                                                      reference["per_draw"],strict=True)]
    assert max(gaps)<replay.TOLERANCE
    result.update(diffusion_gaps=gaps,seconds=perf_counter()-start,draw_seeds=study.DRAWS)
    return result


@torch.no_grad()
def timing(bc,stats,dp,d,alpha):
    # Includes two independent forward passes for interior weights and noise generation.
    assert 0<alpha<1
    result = {}
    for weight in (0.,alpha,1.):
        times = []
        torch.cuda.reset_peak_memory_stats()
        for idx in d["val"][:130].split(1):
            torch.cuda.synchronize()
            start = perf_counter()
            noise = torch.randn(1,8,6,device=idx.device) if weight else None
            out = command(bc,stats,dp,d,idx,weight,noise)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000)
        assert torch.isfinite(out).all()
        result[str(weight)] = dict(ms_p50_p95=np.percentile(times[30:],[50,95]).tolist(),
                                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return result


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    d = models.read(KIND,"cpu")
    bc,stats,_,epoch = models.initial(KIND,"bc","cpu")
    assert epoch==12
    dp,reference = diffusion(d)
    result = evaluate(bc,stats,dp,reference,d)
    expected = 0.065249  # rounded video_bc initial from the Phase 9b display
    assert abs(result["grid"][0]["mean"]["rmse"]-expected)<replay.TOLERANCE
    report = dict(source_sha256=vf.digest(Path(__file__)),split_sha256=vf.SPLIT,
                  input_sha256=models.DATA[KIND],bc_run=models.INITIAL["bc"],bc_epoch=epoch,
                  diffusion_run=replay.RUN,diffusion_epoch=EPOCH,replay_sha256=REPLAY,seed=models.SEED,
                  validation=result,torch=str(torch.__version__),numpy=np.__version__,seconds=perf_counter()-start)
    for row in result["grid"]:
        print(row["alpha"],row["draws"][0]["rmse"],row["mean"]["rmse"],flush=True)
    Path("/kaggle/working/hybrid_pilot.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
