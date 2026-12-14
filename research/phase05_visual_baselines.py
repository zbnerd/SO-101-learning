"""Kaggle CPU. Sample paired 5 Hz views and measure a visual gripper-state baseline."""

from pathlib import Path
import json
import resource
import subprocess
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from phase02_clustering import SPLIT_HASH, digest, read_input

OUT = Path("/kaggle/working/vision")
VIEWS = ("overhead", "wrist")
STRIDE = 6
H, W = 96, 128


def extract(root, pairs, stream_info):
    # Keep only selected RGB frames in memory. Do not cache video files.
    x = np.empty((len(pairs), 2, H, W, 3), dtype=np.uint8)
    for view_id, view in enumerate(VIEWS):
        for rel, part in pairs.groupby(view+"_file"):
            if digest(root/rel) != stream_info[rel]["sha256"]:
                raise ValueError("Video changed after alignment check")
            targets = dict(zip(part[view+"_index"].astype(int), part.index))
            if len(targets) != len(part):
                raise ValueError("Duplicate camera frame")
            stop = max(targets) + 1
            if min(targets) < 0 or stop > stream_info[rel]["frames"]:
                raise ValueError("Sample outside the verified stream")
            cmd = ["ffmpeg","-nostdin","-loglevel","error","-xerror","-i",str(root/rel),"-map","0:v:0",
                   "-frames:v",str(stop),"-vf",f"scale={W}:{H}:flags=area","-vsync","0",
                   "-pix_fmt","rgb24","-f","rawvideo","-"]
            print(view, rel, "selected", len(targets), "decode through", stop-1, flush=True)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
                for frame in range(stop):
                    raw = ff.stdout.read(H*W*3)
                    if len(raw) != H*W*3:
                        raise ValueError(f"Short decode at {rel} frame {frame}")
                    if frame in targets:
                        x[targets.pop(frame), view_id] = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                if ff.stdout.read(1) or ff.wait() != 0 or targets:
                    raise ValueError(f"Decode count differs for {rel}")
    return x


def main():
    start = perf_counter()
    root, split, pca, _ = read_input()
    assert pca["joint_names"][-1] == "gripper.pos"
    manifest, = Path("/kaggle/input").rglob("video_alignment.json")
    audit = json.loads(manifest.read_text())
    index = manifest.with_name("video_pairs.parquet")
    assert audit["split_sha256"] == SPLIT_HASH and digest(index) == audit["pairs_sha256"]
    pairs = pq.read_table(index,filters=[("split","in",["train","validation"])]).to_pandas()
    pairs = pairs[pairs.frame_index % STRIDE == 0].copy()
    for phase in ("train","validation"):
        eps = set(pairs.loc[pairs.split == phase, "episode_index"])
        assert eps and eps.issubset(split["episode_ids"][phase])
    keys = ["episode_index","frame_index"]
    labels = pq.read_table(root/"data", columns=keys+["observation.state"],
                          filters=[("episode_index","in",pairs.episode_index.unique().tolist())]).to_pandas()
    pairs = pairs.merge(labels, on=keys, how="left", validate="one_to_one").sort_values(keys).reset_index(drop=True)
    y = np.stack(pairs["observation.state"])[:,5].astype(np.float64)
    assert np.isfinite(y).all()
    train = pairs.split.to_numpy() == "train"
    x = extract(root,pairs,audit["streams"])
    print("Sampled",x.shape,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    cache = OUT/"paired_5hz.npz"
    np.savez(cache, images=x, gripper=y, train=train, episode=pairs.episode_index.to_numpy(),
             frame=pairs.frame_index.to_numpy())
    # One 16x16 pixel average per color channel and view.
    features = x.reshape(len(x),2,6,16,8,16,3).mean((3,5))
    scores = {}
    def measure(pred):
        out = {}
        for name,mask in (("train",train),("validation",~train)):
            residual = pred[mask]-y[mask]
            ep = pairs.episode_index.to_numpy()[mask]
            per_ep = [np.sqrt(np.mean(residual[ep==i]**2)) for i in np.unique(ep)]
            out[name] = {"rmse":float(np.sqrt(np.mean(residual**2))),"mae":float(np.abs(residual).mean()),
                         "mean_episode_rmse":float(np.mean(per_ep))}
        return out
    scores["mean"]=measure(np.full_like(y,y[train].mean()))
    for label,views in (("overhead",[0]),("wrist",[1]),("both",[0,1])):
        raw = features[:,views].reshape(len(y),-1)
        scaler = StandardScaler().fit(raw[train])
        z = scaler.transform(raw)
        t0 = perf_counter()
        reg = Ridge(alpha=100.0).fit(z[train],y[train])
        seconds = perf_counter()-t0
        scores[label]=measure(reg.predict(z))
        latency = []
        for row in raw[~train][:230]:
            t0 = perf_counter()
            reg.predict(scaler.transform(row[None]))
            latency.append((perf_counter()-t0)*1000)
        scores[label].update(fit_seconds=seconds,ms_p50_p95=np.percentile(latency[30:],[50,95]).tolist())
    result={"source_sha256":digest(Path(__file__)),"split_sha256":SPLIT_HASH,"pairs_sha256":audit["pairs_sha256"],
            "cache_sha256":digest(cache),"stride":STRIDE,"shape":list(x.shape),"alpha":100.0,
            "train":int(train.sum()),"validation":int((~train).sum()),"metrics":scores,
            "sklearn":sklearn.__version__,"numpy":np.__version__,"ffmpeg":subprocess.check_output(
                ["ffmpeg","-version"],text=True).splitlines()[0],"seconds":perf_counter()-start,
            "peak_rss_mib_parent":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    (OUT/"visual_baselines.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    fig, ax = plt.subplots(figsize=(7,4),layout="constrained")
    for i,phase in enumerate(("train","validation")):
        ax.bar(np.arange(4)+0.38*(i-0.5), [s[phase]["rmse"] for s in scores.values()],0.38,label=phase)
    ax.set(xticks=range(4),xticklabels=list(scores),ylabel="Gripper RMSE (dataset units)",title="Visual proxy at 5 Hz")
    ax.legend()
    fig.savefig(OUT/"visual_baselines.png",dpi=145)
    plt.close(fig)
    print(result,flush=True)


if __name__ == "__main__":
    main()
