"""Final locked evaluation of the 5 Hz image-only gripper observation probe on Kaggle CPU."""

from pathlib import Path
import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from phase02_clustering import read_input
import phase05_visual_baselines as vb
import phase05_visual_features as vf

OUT = Path("/kaggle/working/gripper_test")
RUN_HASH = "cca6d727d04f6542c7d98b0a63105e3c3cdfbc00041c6a28736528e9c66a495f"
LOCK = {"dual": [5, 11, 8], "wrist": [4, 11, 9], "dropout": [9, 12, 9]}
PRIMARY = "dropout"


def test_pairs(known_episodes):
    root, split, pca, _ = read_input()
    assert pca["joint_names"][-1] == "gripper.pos"
    meta, = Path("/kaggle/input").rglob("video_alignment.json")
    info = json.loads(meta.read_text())
    pairs = meta.with_name("video_pairs.parquet")
    assert info["split_sha256"] == vf.SPLIT and vf.digest(pairs) == info["pairs_sha256"]
    assert info["pairs_sha256"] == "156ddbb5cd7774b92395d4f51ad5aa7dded9cec069a61cdf51af64cf352d9afe"
    t = pq.read_table(pairs,filters=[("split","=","test")]).to_pandas()
    assert len(t) == info["split_counts"]["test"]["verified_frames"] == 2703
    t = t[t.frame_index % vb.STRIDE == 0].copy()
    episodes = sorted(set(t.episode_index))
    assert set(episodes).issubset(split["episode_ids"]["test"])
    assert len(episodes) == 4 and set(episodes).isdisjoint(known_episodes)
    keys = ["episode_index","frame_index"]
    labels = pq.read_table(root/"data",columns=keys+["observation.state"],
                           filters=[("episode_index","in",episodes)]).to_pandas()
    t = t.merge(labels,on=keys,how="left",validate="one_to_one").sort_values(keys).reset_index(drop=True)
    y = np.stack(t["observation.state"])[:,5].astype(np.float64)
    assert np.isfinite(y).all()
    rgb = vb.extract(root,t,info["streams"])
    return rgb,y,t.episode_index.to_numpy()


def predict(net, stats, rgb):
    x = torch.from_numpy(rgb).float().permute(0,1,4,2,3)/255
    mu, sd = [torch.tensor(stats[k]).reshape(1,2,3,1,1) for k in ("rgb_mean","rgb_std")]
    z = torch.cat([net(b) for b in ((x-mu)/sd).split(vf.BATCH)])
    return z.double().numpy()*stats["target_std"] + stats["target_mean"]


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    run_path, = Path("/kaggle/input").rglob("stability.json")
    run = json.loads(run_path.read_text())
    assert vf.digest(run_path)==RUN_HASH and run["split_sha256"]==vf.SPLIT
    assert vf.digest(Path(vf.__file__))==run["encoder_sha256"] and run["seeds"]==[43,44,45]
    cache, = Path("/kaggle/input").rglob("paired_5hz.npz")
    assert vf.digest(cache)==run["cache_sha256"]
    with np.load(cache, allow_pickle=False) as arr:
        known = set(arr["episode"])
        val = ~arr["train"]
        assert val.sum()==500 and len(known)==39
        val_rgb, val_y = arr["images"][val], arr["gripper"][val]
    models, checks = {}, {}
    for method,epochs in LOCK.items():
        for seed,epoch in zip(run["seeds"],epochs,strict=True):
            key = f"{method}_{seed}"
            rec = run["runs"][key]
            ck = torch.load(run_path.with_name(key+".pt"),map_location="cpu",weights_only=True)
            assert ck["seed"]==seed and ck["epoch"]==rec["best_epoch"]==epoch
            assert ck["source_sha256"]==run["source_sha256"] and ck["split_sha256"]==vf.SPLIT
            assert ck["cache_sha256"]==run["cache_sha256"]
            assert [ck["views"],vf.LR,ck["dropout"]]==run["conditions"][method]
            model = vf.VisualProbe("cnn",ck["views"])
            if ck["dropout"]:
                model.head = nn.Sequential(*list(model.head.children())[:-1],
                                           nn.Dropout(ck["dropout"]),model.head[-1])
            model.load_state_dict(ck["state_dict"],strict=True)
            model.eval()
            models[key] = (model,ck["stats"])
            diff = predict(*models[key],val_rgb)-val_y
            checks[key] = abs(float(np.sqrt(np.mean(diff**2)))-rec["curve"][epoch-1]["val_rmse"])
    print("Validation reproduction gaps",checks,flush=True)
    assert max(checks.values()) < 1e-4
    print("Locked before Test",PRIMARY,LOCK,flush=True)
    x,y,ep = test_pairs(known)
    masks = [ep==i for i in np.unique(ep)]
    def scores(pred):
        err = pred-y
        rmses = [float(np.sqrt(np.mean(err[m]**2))) for m in masks]
        return {"rmse":float(np.sqrt(np.mean(err**2))),"mae":float(np.mean(np.abs(err))),
                "episode_rmse":rmses,"macro_rmse":float(np.mean(rmses))}
    results = {k:scores(predict(*v,x)) for k,v in models.items()}
    avg = {k:{m:float(np.mean([results[f"{k}_{s}"][m] for s in run["seeds"]]))
              for m in ("rmse","mae","macro_rmse")} for k in LOCK}
    report = {"locked_epochs":LOCK,"primary":PRIMARY,"seeds":run["seeds"],"stride":vb.STRIDE,
              "source_sha256":vf.digest(Path(__file__)),"run_sha256":RUN_HASH,
              "split_sha256":vf.SPLIT,"cache_sha256":run["cache_sha256"],
              "torch":str(torch.__version__),"numpy":np.__version__,"validation_abs_gaps":checks,
              "counts":[int(m.sum()) for m in masks],"test":results,"seed_means":avg,
              "mean_baseline":scores(next(iter(models.values()))[1]["target_mean"]),
              "seconds_before_plot":perf_counter()-start}
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"gripper_test.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for k in LOCK:
        vals = [results[f"{k}_{s}"] for s in run["seeds"]]
        axes[0].plot(run["seeds"],[v["rmse"] for v in vals],"o-",label=k)
        axes[1].plot(range(1,5),np.mean([v["episode_rmse"] for v in vals],axis=0),"o-",label=k)
    axes[0].set(title="Test RMSE by training seed",xticks=run["seeds"],xlabel="Seed")
    axes[1].set(title="Test episode RMSE, mean over seeds",xticks=range(1,5),xlabel="Episode (ordinal)")
    for ax in axes:
        ax.set_ylabel("Gripper RMSE")
        ax.legend()
        ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"gripper_test.png",dpi=145)
    plt.close(fig)
    print(avg,flush=True)


if __name__=="__main__":
    main()
