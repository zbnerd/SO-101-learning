"""Kaggle CPU only. Frozen 6b checkpoint reproduction followed by one matched action Test."""
import json
from pathlib import Path
import resource
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch

from phase02_clustering import STATE, ACTION, INPUT, SPLIT_HASH, digest, read_input
from phase05_gripper_test import test_pairs
from phase06_bc_baselines import scores
import phase06_bc_models as bc

OUT = Path("/kaggle/working/bc_test")
RUN = "f3dbc85a599d202269fd05aefe50b6b27ca7be5dec167f36a4e790d156ae3539"
PRIMARY = "history_cnn"
LOCK = {"state":[9,19,11], "history":[20,8,13], "resnet":[12,14,13], PRIMARY:[12,16,16]}


def predict(model, stats, x, rgb):
    vis = None
    if model.encoder is not None:
        vis = (rgb-stats["rgb_mean"])/stats["rgb_sd"]
    return torch.cat([model(x[i:i+64], None if vis is None else vis[i:i+64])
                      for i in range(0,len(x),64)]).double().numpy()


def linear(weights, x, h):
    return x[:,:6*(h+1)] @ weights[f"ridge_h{h}_coef"].T + weights[f"ridge_h{h}_intercept"]


def test_data(known, stats):
    # Same decoded RGB order as the prior gripper probe, with causal history eligibility.
    rgb, grip, ep = test_pairs(known)
    root, split, pca, info = read_input()
    assert pca["joint_names"].tolist() == info["features"][ACTION]["names"]
    pca.close()
    assert set(ep).issubset(split["episode_ids"]["test"]) and set(ep).isdisjoint(known)
    table = pq.read_table(root/"data",columns=["episode_index","frame_index",STATE,ACTION],
                          filters=[("episode_index","in",np.unique(ep).tolist())])
    table = table.sort_by([("episode_index","ascending"),("frame_index","ascending")])
    e,f = (table[k].to_numpy() for k in ("episode_index","frame_index"))
    q,a = (np.asarray(table[k].to_pylist(),dtype=np.float64) for k in (STATE,ACTION))
    index = np.flatnonzero(f%6==0)
    assert np.array_equal(e[index],ep) and np.array_equal(q[index,5],grip)
    keep = f[index] >= 8
    now = index[keep]
    lag = np.arange(1,9)
    past = now[:,None]-lag
    assert past.min()>=0 and np.all(e[past]==e[now,None]) and np.all(f[past]==f[now,None]-lag)
    features = np.column_stack((q[now],(q[now,None,:]-q[past]).reshape(len(now),-1)))
    x = (features-stats["mean"].numpy()) / stats["sd"].numpy()
    y = (a[now]-q[now])/stats["action_sd"].numpy()
    assert x.shape==(444,54) and np.isfinite(x).all() and np.isfinite(y).all()
    return x,y,e[now],torch.from_numpy(rgb[keep]).permute(0,1,4,2,3).float()/255


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    path, = INPUT.rglob("bc_gpu.json")
    baseline, = INPUT.rglob("bc_baselines.json")
    audit, = INPUT.rglob("bc_check.json")
    run = json.loads(path.read_text())
    assert digest(path)==RUN and run["neural_candidate"]==PRIMARY and run["seeds"]==[43,44,45]
    assert digest(baseline)==run["baseline_sha256"]==bc.BASELINE and digest(audit)==run["check_sha256"]
    check = json.loads(audit.read_text())
    assert digest(Path(bc.__file__))==check["source_sha256"] and run["split_sha256"]==SPLIT_HASH
    assert digest(Path(bc.vf.__file__))==check["encoder_sha256"]
    x,y,tr,ep,rgb,stats = bc.load_data(torch.device("cpu"))
    val_x, val_y, val_rgb = x[~tr],y[~tr].double().numpy(),rgb[~tr]
    known = set(ep.tolist())
    scale = stats["action_sd"].numpy()
    models, gaps = {}, {}
    for name,epochs in LOCK.items():
        for seed,epoch in zip(run["seeds"],epochs,strict=True):
            key = f"{name}_{seed}"
            trial = run["runs"][key]
            ck = torch.load(path.with_name(key+".pt"),map_location="cpu",weights_only=True)
            assert (ck["name"],ck["seed"],ck["epoch"])==(name,seed,epoch)
            assert epoch==trial["best_epoch"] and ck["split_sha256"]==SPLIT_HASH
            assert ck["check_sha256"]==digest(audit) and ck["baseline_sha256"]==bc.BASELINE
            for field,value in stats.items():
                torch.testing.assert_close(ck["stats"][field],value,rtol=1e-5,atol=1e-6)
            model = bc.Policy(name)
            model.load_state_dict(ck["state_dict"],strict=True)
            models[key] = (model.eval(),ck["stats"])
            pred = predict(*models[key],val_x,val_rgb)
            gaps[key] = abs(float(np.sqrt(np.mean((pred-val_y)**2)))-trial["curve"][epoch-1]["val_rmse"])
    with np.load(baseline.with_name("bc_ridge.npz")) as weights:
        for h in (0,8):
            k = f"ridge_h{h}"
            pred = linear(weights,val_x.numpy().astype(float),h)
            gaps[k] = abs(float(np.sqrt(np.mean((pred-val_y)**2)))-json.loads(baseline.read_text())["scores"][k]["validation"]["rmse"])
        print("Frozen Validation gaps",gaps,flush=True)
        assert max(gaps.values()) < 1e-4
        del rgb,x,y
        test_x, test_y, groups, images = test_data(known,stats)
        results = {"hold":scores(-test_y,groups,scale)}
        for h in (0,8):
            results[f"ridge_h{h}"] = scores(linear(weights,test_x,h)-test_y,groups,scale)
    for key,model in models.items():
        pred = predict(*model,torch.from_numpy(test_x).float(),images)
        results[key] = scores(pred-test_y,groups,scale)
    averages = {k:results[k] for k in ("hold","ridge_h0","ridge_h8")}
    for name in LOCK:
        vals = [results[f"{name}_{s}"] for s in run["seeds"]]
        averages[name] = {m:np.mean([v[m] for v in vals],axis=0).tolist() for m in vals[0]}
    report = dict(source_sha256=digest(Path(__file__)),run_sha256=RUN,split_sha256=SPLIT_HASH,
                  baseline_sha256=bc.BASELINE,check_sha256=run["check_sha256"],locked=LOCK,
                  primary=PRIMARY,seeds=run["seeds"],counts=np.unique(groups,return_counts=True)[1].tolist(),
                  validation_abs_gaps=gaps,test=results,means=averages,torch=str(torch.__version__),
                  numpy=np.__version__,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  seconds_before_plot=perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"bc_test.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,key in zip(axes,("episode_rmse","joint_raw_rmse")):
        for name in ("ridge_h8","history",PRIMARY):
            ax.plot(averages[name][key],"o-",label=name)
        ax.legend()
        ax.grid(axis="y",alpha=.25)
    axes[0].set(xticks=range(4),xticklabels=["T1","T2","T3","T4"],title="Test | Standardized action RMSE")
    axes[1].set(xticks=range(6),xticklabels=["Pan","Lift","Elbow","Flex","Roll","Grip"],title="Test | Joint RMSE in recorded units")
    fig.savefig(OUT/"bc_test.png",dpi=145)
    print({k:v["rmse"] for k,v in averages.items()},flush=True)


if __name__=="__main__":
    main()
