"""Phase 9a/9b on Kaggle CPU. Export every causal 30 Hz observation, fit linear controls."""
import hashlib
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from phase02_clustering import ACTION, INPUT, SPLIT_HASH, STATE, digest, read_input
import phase05_visual_baselines as video

ALIGN = "62563597f97683300ce2bbcc0d0c6c0eab09d1b675230aea9caa446d439eb93d"
PARTS = ("train", "validation")
K = 8


def pairs_for(root, manifest):
    path, = INPUT.rglob("video_alignment.json")
    assert digest(path) == ALIGN
    report = json.loads(path.read_text())
    index = path.with_name("video_pairs.parquet")
    assert report["split_sha256"] == SPLIT_HASH and report["inputs"] == manifest["input_hashes"]
    assert digest(index) == report["pairs_sha256"] and not report["reason_counts"]
    pairs = pq.read_table(index, filters=[("split", "in", list(PARTS))]).to_pandas()
    pairs = pairs.sort_values(["episode_index","frame_index"]).reset_index(drop=True)
    for part in PARTS:
        subset = pairs[pairs.split == part]
        assert set(subset.episode_index).issubset(manifest["episode_ids"][part])
        assert len(subset) == report["split_counts"][part]["verified_frames"]
    for view in video.VIEWS:
        assert not pairs.duplicated([view+"_file", view+"_index"]).any()
    return pairs, report


def read_rows(root, ids):
    cols = ["episode_index","frame_index","timestamp","task_index",STATE,ACTION]
    table = pq.read_table(root/"data", columns=cols, filters=[("episode_index","in",ids)])
    assert all(not table[k].null_count for k in cols)
    ep,fr,t,task = (table[k].to_numpy() for k in cols[:4])
    order = np.lexsort((fr,ep))
    ep,fr,t,task = (x[order] for x in (ep,fr,t,task))
    def vector(key):
        x = pc.list_flatten(table[key])
        assert not x.null_count and np.all(pc.list_value_length(table[key]).to_numpy()==6)
        y = x.to_numpy().reshape(-1,6)[order]
        assert np.isfinite(y).all()
        return y
    q,a = vector(STATE),vector(ACTION)
    assert set(np.unique(ep)) == set(ids)
    starts = np.r_[0,np.flatnonzero(np.diff(ep))+1]
    sizes = np.diff(np.r_[starts,len(ep)])
    assert np.array_equal(fr,np.arange(len(ep))-np.repeat(starts,sizes))
    assert np.all(np.isfinite(t)) and np.all((np.diff(ep)!=0)|(np.diff(t)>0))
    clock = float(np.abs(t.astype(float)-fr/30).max()*1000)
    assert clock < 500/30, clock
    # Check complete native trajectories before fitting. Do not change split membership.
    fingerprints = set()
    for start,n in zip(starts,sizes,strict=True):
        part = slice(start,start+n)
        token = hashlib.sha256(q[part].tobytes()+a[part].tobytes()).digest()
        assert token not in fingerprints, "Duplicate recording, audit before fitting"
        fingerprints.add(token)
    return ep,fr,t,task,q,a,clock


def history(q,fr):
    # Left-pad with the first available observation in this episode, never a future row.
    x = np.empty((len(fr),54),dtype=np.float32)
    x[:,:6] = q
    rows = np.arange(len(fr))
    for lag in range(1,9):
        prev = rows - np.minimum(fr.astype(np.int64),lag)
        assert np.all(fr[prev] == np.maximum(fr.astype(np.int64)-lag,0))
        x[:,6*lag:6*(lag+1)] = q-q[prev]
    assert np.all(x[fr==0,6:]==0)
    return x


def scores(err,ep,sd):
    err = err.astype(np.float64)
    starts = np.r_[0,np.flatnonzero(np.diff(ep))+1]
    sq = np.square(err)
    joint = np.sqrt(sq.mean(0))
    per = np.sqrt(np.add.reduceat(sq.mean(1),starts)/np.diff(np.r_[starts,len(ep)]))
    return dict(rmse=float(np.sqrt(sq.mean())),mae=float(np.abs(err).mean()),macro_rmse=float(per.mean()),
                joint_raw_rmse=(sd*joint).tolist(),arm_rmse=float(np.sqrt(sq[:,:5].mean())),
                gripper_rmse=float(joint[-1]))


def controls(out,x,q,a,train,ep,task,sd):
    y = (a-q)/sd
    scores_by_model, weights, by_task = {},{},{}
    for name,width in (("hold",0),("ridge_h0",6),("ridge_h8",54)):
        costs = {}
        if width:
            reg = Ridge(alpha=1.,solver="cholesky")
            start = perf_counter()
            reg.fit(x[train,:width].astype(np.float64),y[train])
            costs["fit_seconds"] = perf_counter()-start
            weights[name+"_w"],weights[name+"_b"] = reg.coef_,reg.intercept_
            pred = reg.predict(x[:,:width])
            assert np.isfinite(pred).all()
            elapsed = []
            for i in np.flatnonzero(~train)[:230]:
                start = perf_counter()
                reg.predict(x[i:i+1,:width])
                elapsed.append(1000*(perf_counter()-start))
            costs["predict_ms_p50_p95"] = np.percentile(elapsed[30:],[50,95]).tolist()
        else:
            pred = np.zeros_like(y)
        err = pred-y
        scores_by_model[name] = {k:scores(err[m],ep[m],sd) for k,m in zip(PARTS,(train,~train))} | costs
        tasks,inv,cnt = np.unique(task[~train],return_inverse=True,return_counts=True)
        rms = np.sqrt(np.bincount(inv,weights=np.square(err[~train]).mean(1))/cnt)
        by_task[name] = {str(k):dict(n=int(n),rmse=float(r)) for k,n,r in zip(tasks,cnt,rms,strict=True)}
        print(name,scores_by_model[name]["validation"],flush=True)
    np.savez(out/"ridge.npz",**weights)
    return scores_by_model,by_task


def rgb_cache(out,root,pairs,report):
    rgb = video.extract(root,pairs,report["streams"])
    assert rgb.shape == (26271,2,96,128,3)
    np.save(out/"rgb.npy",rgb,allow_pickle=False)
    sums = np.zeros((2,3),np.float64)
    squares = np.zeros_like(sums)
    rows = np.flatnonzero(pairs.split.to_numpy()=="train")
    for i in range(0,len(rows),128):
        block = rgb[rows[i:i+128]].astype(np.float64)/255
        sums += block.sum((0,2,3))
        squares += (block**2).sum((0,2,3))
    count = len(rows)*96*128
    mean = sums/count
    sd = np.sqrt(squares/count-mean**2)
    assert np.all(sd>0)
    return dict(rgb_mean=mean,rgb_sd=sd)


def main(mode):
    assert mode in ("joint","video")
    start = perf_counter()
    out = Path("/kaggle/working")/("full_"+mode)
    out.mkdir(parents=True,exist_ok=True)
    root,manifest,pca,info = read_input()
    names = pca["joint_names"].tolist()
    pca.close()
    assert names==info["features"][ACTION]["names"]==info["features"][STATE]["names"]
    assert info["fps"]==30 and info["codebase_version"]=="v3.0"
    splits = manifest["episode_ids"]
    assert len(set(sum(splits.values(),[])))==sum(map(len,splits.values()))==4367
    pairs,audit = pairs_for(root,manifest)
    rgb_stats = {}
    ids = sorted(splits["train"]+splits["validation"] if mode=="joint" else set(pairs.episode_index.tolist()))
    assert set(ids).isdisjoint(splits["test"])
    ep,fr,t,task,q,a,clock = read_rows(root,ids)
    train = np.isin(ep,splits["train"])
    assert np.array_equal(~train,np.isin(ep,splits["validation"]))
    video_rows = np.flatnonzero(np.isin(ep,pairs.episode_index.unique()))
    for key,col in (("episode_index",ep),("frame_index",fr),("task_index",task),("timestamp",t)):
        assert np.array_equal(pairs[key].to_numpy(),col[video_rows])
    assert np.array_equal(pairs.split.to_numpy()=="train",train[video_rows])
    counts = {}
    for part,mask in zip(PARTS,(train,~train),strict=True):
        sizes = np.unique(ep[mask],return_counts=True)[1]
        expected = manifest["counts"][part] if mode=="joint" else audit["split_counts"][part]
        assert len(sizes)==expected.get("episodes",expected.get("verified"))
        assert mask.sum()==expected.get("frames",expected.get("verified_frames"))
        counts[part] = dict(episodes=len(sizes),frames=int(mask.sum()),tasks=len(np.unique(task[mask])),
                            anchors=int(mask.sum()),left_padded=int((fr[mask]<8).sum()),
                            full_chunks=int(np.maximum(sizes-K+1,0).sum()),excluded=0,
                            valid_by_offset=[int(np.maximum(sizes-j,0).sum()) for j in range(K)])
    print(mode,counts,flush=True)
    if mode=="video":
        rgb_stats = rgb_cache(out,root,pairs,audit)
    with threadpool_limits(limits=1):
        x = history(q,fr)
        scale = StandardScaler().fit(x[train])
        scale.transform(x,copy=False)
        assert np.isfinite(x).all() and np.all(scale.var_>0)
        sd = a[train].astype(float).std(0)
        assert np.all(sd>0)
        # One native command per Train row for diffusion scaling, including episode starts.
        residual = (a[train]-q[train])/sd
        stats = dict(mean=scale.mean_,sd=scale.scale_,action_sd=sd,
                     diff_mean=residual.mean(0),diff_sd=residual.std(0),**rgb_stats)
        assert np.all(stats["diff_sd"]>0)
        scores_by_model,by_task = controls(out,x,q,a,train,ep,task,sd)
    np.savez(out/"rows.npz",x=x,q=q,a=a,train=train,ep=ep,frame=fr,task=task,video_rows=video_rows,**stats)
    fig,ax = plt.subplots(figsize=(6,4),layout="constrained")
    for k in PARTS:
        ax.plot(list(scores_by_model),[r[k]["rmse"] for r in scores_by_model.values()],"o-",label=k)
    ax.set(title=f"30 Hz controls | {mode} cohort",ylabel="Standardized command RMSE")
    ax.legend()
    fig.savefig(out/f"{mode}_controls.png",dpi=135)
    report = dict(mode=mode,source_sha256=digest(Path(__file__)),split_sha256=SPLIT_HASH,
                  dataset="geekdele/so101-bench-real-sample",root=str(root),inputs=manifest["input_hashes"],
                  alignment_sha256=ALIGN,split_counts=manifest["counts"],counts=counts,names=names,
                  video_rows=len(video_rows),clock_max_ms=clock,exact_duplicates_train_validation=0,
                  validation_tasks_absent_from_train=len(set(task[~train])-set(task[train])),
                  fps=30,history=8,chunk=K,alpha=1.,action_sd=sd.tolist(),
                  scores=scores_by_model,validation_by_task=by_task,
                  files={p.name:digest(p) for p in out.iterdir() if p.suffix in (".npz",".npy")},
                  numpy=np.__version__,sklearn=sklearn.__version__,pyarrow=pa.__version__,
                  ffmpeg=subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
                  seconds=perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/f"full_{mode}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(mode,report["seconds"],"seconds",flush=True)
