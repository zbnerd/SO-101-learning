"""Kaggle CPU. Validate saved 9b branches and consecutive command changes without fitting."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import phase09_hybrid_gpu as run
from phase09_hybrid_gpu import hybrid, models, vf

RUN = "42a1c0b4c42a2a6eff525d22acb7e498e04cd7cb44e676d86f869d9280fa6bf6"
OUT = Path("/kaggle/working")
TOL = 1e-4


def rms(z):
    return float(np.sqrt(np.mean(z**2)))


def changes(pred, truth, sd, ep, adjacent):
    # Differences of commanded targets, never differences across a demonstration boundary.
    step = np.diff(pred, axis=0)[adjacent] / sd
    actual = np.diff(truth, axis=0)[adjacent] / sd
    error = step - actual
    frame = np.sqrt(np.mean(error**2, axis=1))
    return dict(command_step_rms=rms(step), delta_rmse=rms(error),
                delta_p95=float(np.percentile(frame, 95)),
                arm_delta_rmse=rms(error[:, :5]), gripper_delta_rmse=rms(error[:, 5]),
                by_episode=[rms(error[ep[1:][adjacent] == e]) for e in np.unique(ep)])


def plot(rows, reference):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, label in zip(axes, ["rmse", "delta_rmse", "command_step_rms"],
                              ["First command RMSE", "Command change RMSE", "Command change RMS"]):
        labels = ["BC", "80/20", "Diffusion"]
        values = np.array([[row[k][key] for k in ("bc", "hybrid", "diffusion")] for row in rows])
        ax.bar(labels, values.mean(axis=0), color=["#30559a", "#008478", "#bf612c"])
        for i, offset in enumerate((-.09, 0., .09)):
            ax.scatter(np.arange(3)+offset, values[i], s=18, color="#17253e", zorder=3)
        ax.set_title(label)
        if key=="command_step_rms":
            ax.axhline(reference, label="Demonstrations", ls="--", color="black")
            ax.legend()
    fig.savefig(OUT/"hybrid_replay.png", dpi=140)
    plt.close(fig)


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    path, = models.INPUT.rglob("hybrid.json")
    assert vf.digest(path)==RUN
    report = json.loads(path.read_text())
    assert report["source_sha256"]==vf.digest(Path(run.__file__))
    assert report["split_sha256"]==vf.SPLIT and report["input_sha256"]==models.DATA["video"]
    prior, = models.INPUT.rglob("hybrid_pilot.json")
    assert vf.digest(prior)==run.PILOT==report["pilot_sha256"]
    assert json.loads(prior.read_text())["source_sha256"]==vf.digest(Path(hybrid.__file__))
    policy = json.loads(path.with_name("policy.json").read_text())
    assert policy==report["policy"] and policy["selected_alpha"]==.2
    assert report["bc"]["best_epoch"]==8
    d = models.read("video", "cpu")
    dp, record = hybrid.diffusion(d)
    assert record["checkpoint_sha256"]==policy["diffusion_sha256"]
    for key in ("epoch08", "best"):
        target = path.with_name(f"video_bc_{key}.pt")
        assert vf.digest(target)==report["bc"]["restored"][key]["sha256"]
        bc, ck = run.load_bc(target, "cpu")
        assert ck["epoch"]==8 and ck["check_sha256"]==run.full.CHECK
        for name, value in d["stats"].items():
            torch.testing.assert_close(value, ck["stats"][name], rtol=0, atol=0)
        if key=="epoch08":
            saved = bc.state_dict()
        else:
            assert vf.digest(target)==policy["bc_sha256"]
            for name, value in bc.state_dict().items():
                torch.testing.assert_close(value, saved[name], rtol=0, atol=0)

    idx = d["val"]
    ep, frame = d["ep"][idx.numpy()], d["frame"][idx.numpy()]
    assert len(idx)==2982 and not d["tr"][idx.numpy()].any() and len(np.unique(ep))==5
    adjacent = ep[1:]==ep[:-1]
    assert adjacent.sum()==2977 and np.all(np.diff(frame)[adjacent]==1)
    truth = d["a"][idx].double().numpy()
    sd = d["stats"]["action_sd"].double().numpy()
    q = d["q"][idx].double().numpy()
    baseline = torch.cat([models.predict(bc, "bc", d, i, d["stats"]) for i in idx.split(64)]).double().numpy()
    ref = changes(truth, truth, sd, ep, adjacent)["command_step_rms"]
    grid = {x["alpha"]:x for x in report["validation"]["grid"]}
    rows = []
    for j, seed in enumerate(report["validation"]["draw_seeds"]):
        noise = torch.randn(len(d["x"]), 8, 6, generator=torch.Generator().manual_seed(seed))
        dp_pred = torch.cat([models.predict(dp, "diffusion", d, i, d["stats"], noise[i])
                             for i in idx.split(64)]).double().numpy()
        row = dict(seed=seed)
        for name, alpha in (("bc", 0.), ("hybrid", policy["selected_alpha"]), ("diffusion", 1.)):
            pred = q + hybrid.mix(baseline, dp_pred, alpha)
            scores = hybrid.metrics((pred-truth)/sd, ep)
            gap = abs(scores["rmse"]-grid[alpha]["draws"][j]["rmse"])
            assert gap < TOL
            row[name] = dict(rmse=scores["rmse"], gpu_gap=gap,
                             **changes(pred, truth, sd, ep, adjacent))
        print(seed, row, flush=True)
        rows.append(row)
    output = dict(run_sha256=RUN, source_sha256=vf.digest(Path(__file__)),
                  split_sha256=vf.SPLIT, input_sha256=models.DATA["video"],
                  frames=len(idx), pairs=int(adjacent.sum()), reference_rms=ref, alpha=policy["selected_alpha"],
                  identical_bc_weights=True, draws=rows, tolerance=TOL, seconds=perf_counter()-start,
                  numpy=np.__version__, torch=str(torch.__version__))
    (OUT/"hybrid_replay.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    plot(rows, ref)


if __name__=="__main__":
    main()
