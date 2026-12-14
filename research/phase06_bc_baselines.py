"""Phase 6a. Matched visual behavior cloning anchors. No Test access or future rows."""
import json
from pathlib import Path
import resource
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from phase02_clustering import ACTION, INPUT, SPLIT_HASH, STATE, digest, read_input

OUT = Path("/kaggle/working/bc_baselines")
CACHE = "2d25a5518687287fe89d06a5e4c5d26ae7101a01361b4d32c7ef7a5bfb6a410b"
HISTORIES = (0, 1, 4, 8)
ALPHA = 1.0


def prepare():
    root, split, pca, info = read_input()
    names = pca["joint_names"].tolist()
    pca.close()
    action_names = info["features"][ACTION]["names"]
    print("Joint order", names, action_names, flush=True)
    assert names == action_names and info["fps"] == 30
    cache, = INPUT.rglob("paired_5hz.npz")
    assert digest(cache) == CACHE
    with np.load(cache, allow_pickle=False) as data:
        ep, fr = data["episode"], data["frame"]
        train, gripper = data["train"], data["gripper"]
    assert np.all(fr % 6 == 0) and train.dtype == bool
    assert len(set(zip(ep,fr))) == len(ep) == 4395
    for name, mask, count in (("train",train,34),("validation",~train,5)):
        assert len(set(ep[mask])) == count and set(ep[mask]).issubset(split["episode_ids"][name])
    assert set(ep[train]).isdisjoint(ep[~train])
    table = pq.read_table(root/"data", columns=["episode_index","frame_index","task_index",STATE,ACTION],
                          filters=[("episode_index","in",np.unique(ep).tolist())])
    table = table.sort_by([("episode_index","ascending"),("frame_index","ascending")])
    assert len(set(table["task_index"].to_pylist())) == 1
    e, f = (table[k].to_numpy() for k in ("episode_index","frame_index"))
    q, a = (np.asarray(table[k].to_pylist(), dtype=np.float64) for k in (STATE,ACTION))
    assert q.shape == a.shape == (len(e),6) and np.isfinite(q).all() and np.isfinite(a).all()
    index = np.flatnonzero(f % 6 == 0)
    assert np.array_equal(ep,e[index]) and np.array_equal(fr,f[index])
    np.testing.assert_allclose(gripper,q[index,5],atol=1e-6,rtol=0)
    keep = np.flatnonzero(fr >= max(HISTORIES))
    now = index[keep]
    lag = np.arange(1,max(HISTORIES)+1)
    past = now[:,None] - lag
    assert past.min() >= 0 and np.all(e[past] == ep[keep,None]) and np.all(f[past] == fr[keep,None]-lag)
    assert len(set(ep[keep])) == 39
    # Current joint coordinates followed by changes from the last eight native 30 Hz states.
    features = np.column_stack((q[now],(q[now,None,:] - q[past]).reshape(len(now),-1)))
    tr = train[keep]
    scaler = StandardScaler().fit(features[tr])
    x = scaler.transform(features)
    scale = a[now[tr]].std(axis=0)
    assert np.all(scale > 0)
    y = (a[now]-q[now])/scale
    assert x.shape == (len(y),54) and np.isfinite(y).all()
    np.savez(OUT/"bc_data.npz", x=x, y=y, train=tr, episode=ep[keep], frame=fr[keep],
             image_index=keep, mean=scaler.mean_, sd=scaler.scale_, action_sd=scale)
    return x, y, ep[keep], tr, scale, names


def scores(diff, ep, scale):
    by_episode = [float(np.sqrt(np.mean(diff[ep==i]**2))) for i in np.unique(ep)]
    return dict(rmse=float(np.sqrt(np.mean(diff**2))), mae=float(np.mean(abs(diff))),
                macro_rmse=float(np.mean(by_episode)), episode_rmse=by_episode,
                joint_raw_rmse=(np.sqrt(np.mean(diff**2,axis=0))*scale).tolist(),
                arm_rmse=float(np.sqrt(np.mean(diff[:,:5]**2))),
                gripper_rmse=float(np.sqrt(np.mean(diff[:,5]**2))))


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, ep, tr, scale, names = prepare()
    scores_by_model, params = {}, {}
    with threadpool_limits(limits=1):
        for h in (None,*HISTORIES):
            if h is None:
                key, pred = "hold", np.zeros_like(y)
                costs = {}
            else:
                key = f"ridge_h{h}"
                z = np.ascontiguousarray(x[:,:6*(1+h)])
                t0 = perf_counter()
                reg = Ridge(alpha=ALPHA,solver="svd").fit(z[tr],y[tr])
                duration = perf_counter()-t0
                pred = reg.predict(z)
                params[key+"_coef"],params[key+"_intercept"] = reg.coef_,reg.intercept_
                timings = []
                for i in np.flatnonzero(~tr)[:230]:
                    row = z[i:i+1]
                    t0 = perf_counter()
                    reg.predict(row)
                    timings.append(1000*(perf_counter()-t0))
                costs = dict(fit_s=duration, predict_p50_p95_ms=np.percentile(timings[30:],[50,95]).tolist())
            scores_by_model[key] = {name:scores(pred[mask]-y[mask],ep[mask],scale)
                                    for name,mask in (("train",tr),("validation",~tr))} | costs
    best = min(HISTORIES, key=lambda h: scores_by_model[f"ridge_h{h}"]["validation"]["rmse"])
    np.savez(OUT/"bc_ridge.npz", **params)
    report = dict(source_sha256=digest(Path(__file__)), split_sha256=SPLIT_HASH,
                  data_sha256=digest(OUT/"bc_data.npz"), cache_sha256=CACHE, names=names,
                  frames=dict(train=int(tr.sum()), validation=int((~tr).sum())), history_hz=30,
                  sample_hz=5, histories=HISTORIES, alpha=ALPHA, train_action_sd=scale.tolist(),
                  selected_history=best, scores=scores_by_model, sklearn=sklearn.__version__,
                  numpy=np.__version__, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  seconds_before_plot=perf_counter()-start)
    (OUT/"bc_baselines.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Validation", {k:v["validation"]["rmse"] for k,v in scores_by_model.items()},flush=True)
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,metric,title in zip(axes,("rmse","macro_rmse"),("Frame-weighted","Episode mean")):
        for group in ("train","validation"):
            ax.plot(["Hold","H0","H1","H4","H8"],[m[group][metric] for m in scores_by_model.values()],
                    "o-",label=group)
        ax.set(title=title,ylabel="Standardized action RMSE")
        ax.grid(axis="y",alpha=.2)
        ax.legend()
    fig.savefig(OUT/"bc_baselines.png",dpi=145)


if __name__ == "__main__":
    main()
