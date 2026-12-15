"""Phase 7a. Causal 5 Hz anchors, masked native 30 Hz targets, and linear chunk controls."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from phase02_clustering import ACTION, INPUT, SPLIT_HASH, STATE, digest, read_input

OUT = Path("/kaggle/working/chunks")
BASE = "6be0b7e10bec76bd5ff84b9dd25f8b6e2e68e0e741081392bed037f29223e084"
K, STEP = 16, 6


def targets(root,ep,frame,scale):
    table = pq.read_table(root/"data",columns=["episode_index","frame_index",STATE,ACTION],
                           filters=[("episode_index","in",np.unique(ep).tolist())])
    table = table.sort_by([("episode_index","ascending"),("frame_index","ascending")])
    e,f = (table[k].to_numpy() for k in ("episode_index","frame_index"))
    q,a = (np.asarray(table[k].to_pylist(),dtype=np.float64) for k in (STATE,ACTION))
    assert np.isfinite(q).all() and np.isfinite(a).all()
    assert np.all((np.diff(e)!=0) | (np.diff(f)==1))
    now = np.flatnonzero((f%STEP==0)&(f>=8))
    assert np.array_equal(ep,e[now]) and np.array_equal(frame,f[now])
    skip = np.arange(K)
    future = now[:,None]+skip
    ix = np.minimum(future,len(e)-1)
    valid = (future<len(e)) & (e[ix]==ep[:,None])
    assert valid[:,0].all() and np.all(np.diff(valid.astype(int),axis=1)<=0)
    assert np.all(f[ix][valid]==(frame[:,None]+skip)[valid])
    target = np.zeros((len(ep),K,6))
    rows,offsets = np.nonzero(valid)
    target[rows,offsets] = (a[future[rows,offsets]] - q[now[rows]])/scale
    # Every eligible 30 Hz command occurs exactly once in the first six slots.
    slots = future[:,:STEP][valid[:,:STEP]]
    assert np.array_equal(slots,np.flatnonzero(f>=12))
    return target,valid,q[now]/scale


def combine(pred, origin, ep, frame, ensemble):
    """Commands at the next six instants. Convert older residuals to the current origin."""
    horizon = pred.shape[1]
    if horizon==1:
        return np.repeat(pred,STEP,axis=1)
    out = pred[:,:STEP].copy()
    if not ensemble:
        return out
    count = np.ones((len(ep),STEP,1))
    for lag in range(STEP,horizon,STEP):
        shift = lag//STEP
        current = np.flatnonzero((ep[shift:]==ep[:-shift]) & (frame[shift:]-frame[:-shift]==lag))+shift
        older = current-shift
        length = min(STEP,horizon-lag)
        out[current,:length] += pred[older,lag:lag+length]+(origin[older]-origin[current])[:,None,:]
        count[current,:length] += 1
    return out/count


def measure(pred, target, valid, origin, ep, frame, ensemble=False):
    out = combine(pred,origin,ep,frame,ensemble)
    err = out-target[:,:STEP]
    mask = valid[:,:STEP]
    d = err[mask]
    per = [float(np.sqrt(np.mean(err[ep==i][mask[ep==i]]**2))) for i in np.unique(ep)]
    return dict(rmse=float(np.sqrt(np.mean(d**2))),mae=float(np.abs(d).mean()),
                arm_rmse=float(np.sqrt(np.mean(d[:,:5]**2))),gripper_rmse=float(np.sqrt(np.mean(d[:,5]**2))),
                macro_rmse=float(np.mean(per)),episode_rmse=per,
                step_rmse=[float(np.sqrt(np.mean(err[mask[:,t],t]**2))) for t in range(STEP)])


def main():
    start = perf_counter()
    root, frozen, pca, info = read_input()
    assert pca["joint_names"].tolist()==info["features"][ACTION]["names"] and info["fps"]==30
    pca.close()
    path, = INPUT.rglob("bc_baselines.json")
    assert digest(path)==BASE
    b = json.loads(path.read_text())
    data = path.with_name("bc_data.npz")
    assert digest(data)==b["data_sha256"] and b["split_sha256"]==SPLIT_HASH
    with np.load(data) as p:
        x,y,tr,ep,frame,scale = (p[k] for k in ("x","y","train","episode","frame","action_sd"))
    for name,mask in (("train",tr),("validation",~tr)):
        assert set(ep[mask]).issubset(frozen["episode_ids"][name])
    assert len(np.unique(ep))==39 and np.all(np.diff(ep)>=0)
    target,valid,origin = targets(root,ep,frame,scale)
    np.testing.assert_allclose(target[:,0],y,atol=1e-10,rtol=0)
    # Oracle identity is solely an indexing assertion. No label is fed to the predictors.
    for horizon in (8,16):
        restored = combine(target[:,:horizon],origin,ep,frame,True)
        mask = valid[:,:STEP]
        np.testing.assert_allclose(restored[mask],target[:,:STEP][mask],atol=1e-10,rtol=0)
    pred = np.empty_like(target)
    weights = {}
    t0 = perf_counter()
    with threadpool_limits(limits=1):
        for j in range(K):
            rows = tr & valid[:,j]
            model = Ridge(alpha=1.0,solver="svd").fit(x[rows],target[rows,j])
            pred[:,j] = model.predict(x)
            weights[f"coef_{j}"],weights[f"bias_{j}"] = model.coef_,model.intercept_
    fit = perf_counter()-t0
    scores,counts = {},{}
    for name,m in (("train",tr),("validation",~tr)):
        counts[name] = dict(anchors=int(m.sum()),commands=int(valid[m,:STEP].sum()),
                            valid_by_offset=valid[m].sum(0).tolist())
        args = target[m],valid[m],origin[m],ep[m],frame[m]
        scores[name] = {"hold":measure(np.zeros_like(pred[m,:1]),*args)}
        for k in (1,8,16):
            scores[name][f"ridge_k{k}"] = measure(pred[m,:k],*args)
            if k>1:
                scores[name][f"ridge_k{k}_ensemble"] = measure(pred[m,:k],*args,ensemble=True)
        assert abs(scores[name]["ridge_k1"]["step_rmse"][0]-b["scores"]["ridge_h8"][name]["rmse"]) < 1e-8
        assert scores[name]["ridge_k8"] == scores[name]["ridge_k16"]
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez(OUT/"chunks.npz",target=target,valid=valid,origin=origin,ep=ep,frame=frame,train=tr)
    np.savez(OUT/"ridge_chunks.npz",**weights)
    report = dict(source_sha256=digest(Path(__file__)),baseline_sha256=BASE,split_sha256=SPLIT_HASH,
                  chunks_sha256=digest(OUT/"chunks.npz"),counts=counts,scores=scores,step=STEP,
                  horizon=K,fit_predict_seconds=fit,numpy=np.__version__,sklearn=sklearn.__version__,
                  seconds_before_plot=perf_counter()-start)
    (OUT/"chunks.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    for label,v in scores["validation"].items():
        if label!="ridge_k16":
            ax.plot(range(STEP),v["step_rmse"],"o-",label=label)
    ax.set(xlabel="Command offset at 30 Hz",ylabel="Standardized RMSE",title="Validation | 5 Hz updates")
    ax.legend(fontsize=8)
    fig.savefig(OUT/"chunks.png",dpi=150)
    print(counts,{k:v["rmse"] for k,v in scores["validation"].items()},flush=True)


if __name__ == "__main__":
    main()
