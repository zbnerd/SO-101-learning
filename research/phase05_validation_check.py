"""Validation diagnostics only. No fitting, new splits or Test access."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import phase05_visual_features as vf

REPORT_HASH = "624c0a1eb224ae3e6360231b190a8ff7ab1de583c14d5328c7838b2000f89159"
OUT = Path("/kaggle/working/validation_check")


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    report_path, = Path("/kaggle/input").rglob("visual_features.json")
    assert vf.digest(report_path) == REPORT_HASH
    run = json.loads(report_path.read_text())
    assert vf.digest(Path(vf.__file__)) == run["source_sha256"]
    cache, = Path("/kaggle/input").rglob("paired_5hz.npz")
    assert vf.digest(cache) == run["baseline"]["cache_sha256"]
    with np.load(cache, allow_pickle=False) as data:
        val = ~data["train"]
        ep = data["episode"][val]
        assert len(set(ep)) == 5 and set(ep).isdisjoint(data["episode"][~val])
        assert val.sum() == run["baseline"]["validation"] == 500
        images = torch.from_numpy(data["images"][val]).permute(0, 1, 4, 2, 3).float() / 255
        y = torch.as_tensor(data["gripper"][val], dtype=torch.float32)
    params = run["stats"]
    mu, sigma = [torch.tensor(params[k]).reshape(1, 2, 3, 1, 1) for k in ("rgb_mean", "rgb_std")]
    images = (images - mu) / sigma
    target = (y - params["target_mean"]) / params["target_std"]
    masks = [ep == i for i in np.unique(ep)]
    counts = [int(m.sum()) for m in masks]
    report = {"gpu_sha256": REPORT_HASH, "script_sha256": vf.digest(Path(__file__)),
              "split_sha256": vf.SPLIT, "counts": counts, "torch": str(torch.__version__),
              "absolute_tolerance": 1e-4, "models": {}}
    for key, candidate in run["candidates"].items():
        ckpt = torch.load(report_path.with_name(key + ".pt"), map_location="cpu", weights_only=True)
        assert ckpt["source_sha256"] == run["source_sha256"] and ckpt["split_sha256"] == vf.SPLIT
        assert ckpt["cache_sha256"] == run["baseline"]["cache_sha256"] and ckpt["stats"] == params
        assert ckpt["epoch"] == candidate["best_epoch"]
        assert ckpt["family"] == candidate["family"] and ckpt["views"] == candidate["views"]
        net = vf.VisualProbe(ckpt["family"], ckpt["views"])
        net.load_state_dict(ckpt["state_dict"], strict=True)
        net.eval()
        pred = torch.cat([net(batch) for batch in images.split(run["batch"])])
        error = ((pred - target) * params["target_std"]).double().numpy()
        sq = error**2
        assert np.isfinite(sq).all()
        rmse = float(np.sqrt(sq.mean()))
        gap = abs(rmse - candidate["validation"]["rmse"])
        report["models"][key] = {
            "val_rmse": rmse, "gpu_difference": gap, "reproduced": gap < report["absolute_tolerance"],
            "episode_rmse": [float(np.sqrt(sq[m].mean())) for m in masks],
            "episode_sse_share": [float(sq[m].sum()/sq.sum()) for m in masks],
            "omit_one_rmse": [float(np.sqrt(sq[~m].mean())) for m in masks],
            "largest_5pct_sse_share": float(np.sort(sq)[-25:].sum()/sq.sum()),
            "absolute_error_p50_p95": np.percentile(np.abs(error), [50, 95]).tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    report["seconds_before_plot"] = perf_counter() - start
    (OUT/"validation_check.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    fig, (a,b) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    x = np.arange(len(counts))
    for i, (name, label) in enumerate([("cnn_wrist","Wrist CNN"), ("cnn_both","Dual CNN")]):
        item = report["models"][name]
        a.bar(x + (i - 0.5)*0.36, item["episode_rmse"], 0.36, label=label)
        b.plot(x, item["omit_one_rmse"], marker="o", label=label)
    a.set(title="Validation by episode", ylabel="Gripper RMSE", xticks=x,
          xticklabels=[f"E{i+1} (n={n})" for i,n in enumerate(counts)])
    a.tick_params(axis="x", labelrotation=25)
    b.set(title="Same weights, one episode omitted", ylabel="Remaining validation RMSE",
          xticks=x, xticklabels=[f"omit E{i+1}" for i in x])
    for ax in (a,b):
        ax.legend()
        ax.grid(axis="y",alpha=.18)
    fig.savefig(OUT/"validation_episodes.png",dpi=145)
    plt.close(fig)
    print(report,flush=True)


if __name__ == "__main__":
    main()
