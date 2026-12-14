"""SO-101 Phase 4. Run with torchrun in a two-T4 Kaggle Draft Session."""

import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, distributed as dist
from torch.nn.parallel import DistributedDataParallel

from phase04_dynamics_baselines import (
    ROLLOUT, SEED, SPLIT_HASH, digest, frames, read_input, selection, summarize,
)

OUT = Path("/kaggle/working/phase04_gpu")
CPU_HASH = "872bf9805a965c51259ef96057d71646cdaa7af3b55c70b032337aa69856f1e5"
FAMILIES = ("mlp", "lstm", "transformer")
HISTORIES = (0, 8)
BATCH, EPOCHS, PATIENCE = 4096, 12, 3
LR, WEIGHT_DECAY = 0.002, 0.0001


def load_data(device):
    root, frozen, pca, info = read_input()
    summary, = [p for p in Path("/kaggle/input").rglob("dynamics_summary.json")
                if digest(p) == CPU_HASH]
    cpu = json.loads(summary.read_text())
    if cpu["split_sha256"] != SPLIT_HASH or cpu["inputs"] != frozen["input_hashes"] or info["fps"] != 30:
        raise ValueError("Unexpected CPU baseline, input hashes or control rate")
    with np.load(summary.with_name("dynamics_linear_parameters.npz")) as params:
        stats = {k: params[k] for k in ("state_mean", "state_scale", "action_mean", "action_scale")}
        coefficients = params["coefficients"]
        if int(params["history"]) != 8:
            raise ValueError("Expected H=8 Ridge baseline")
    np.testing.assert_array_equal(stats["state_mean"], pca["input_mean"])
    np.testing.assert_array_equal(stats["state_scale"], pca["input_scale"])
    episodes, frame_ids, x, a = frames(root)
    windows = selection(episodes, frame_ids, frozen)
    counts = {s: {"one_step": len(w["one_step"]), "rollout": len(w["rollout"]),
                  "rollout_episodes": w["rollout_episodes"]} for s, w in windows.items()}
    if counts != cpu["windows"]:
        raise ValueError("Window counts differ from CPU baseline")
    x = (x - stats["state_mean"]) / stats["state_scale"]
    a = (a - stats["action_mean"]) / stats["action_scale"]
    rows = windows["train"]["one_step"]
    stats["delta_rms"] = np.sqrt(np.mean((x[rows + 1] - x[rows]) ** 2, axis=0))
    if not np.all(stats["delta_rms"] > 0):
        raise ValueError("Degenerate training target")
    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=torch.float32)
    indices = {s: {k: torch.as_tensor(w[k], device=device) for k in ("one_step", "rollout")}
               for s, w in windows.items()}
    return tensor(x), tensor(a), indices, stats, cpu, coefficients


class Dynamics(nn.Module):
    """Predict the change in standardized state given only x[t] and a[t-H:t+1]."""

    def __init__(self, family, history, delta_rms):
        super().__init__()
        self.family = family
        self.register_buffer("lags", torch.arange(-history, 1))
        self.register_buffer("scale", torch.as_tensor(delta_rms, dtype=torch.float32))
        if family == "mlp":
            self.encoder = nn.Sequential(nn.Linear(6 * (history + 2), 128), nn.SiLU(),
                                         nn.Linear(128, 64), nn.SiLU())
        elif family == "lstm":
            self.encoder = nn.LSTM(12, 64, batch_first=True)
        elif family == "transformer":
            self.project = nn.Linear(12, 64)
            self.position = nn.Parameter(torch.randn(1, history + 1, 64) * 0.02)
            self.encoder = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True,
                activation="gelu")
        else:
            raise ValueError(family)
        self.head = nn.Linear(64, 6)

    def forward(self, current, actions, rows):
        commands = actions[rows[:, None] + self.lags]
        if self.family == "mlp":
            hidden = self.encoder(torch.cat((current, commands.flatten(1)), dim=1))
        else:
            tokens = torch.cat((current[:, None, :].expand_as(commands), commands), dim=2)
            if self.family == "lstm":
                hidden = self.encoder(tokens)[0][:, -1]
            else:
                hidden = self.encoder(self.project(tokens) + self.position)[:, -1]
        return current + self.scale * self.head(hidden)


def shard():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


@torch.no_grad()
def evaluate(model, x, a, windows, scale):
    """Sum errors across disjoint rank slices before taking roots, including odd counts."""
    rank, world = shard()
    model.eval()
    one, starts = windows["one_step"], windows["rollout"]
    sums = torch.zeros(ROLLOUT + 1, 2, 6, device=x.device, dtype=torch.float64)

    def record(i, error):
        e = error.double()
        sums[i, 0] += e.abs().sum(0)
        sums[i, 1] += e.square().sum(0)

    for rows in one[rank::world].split(BATCH):
        record(0, model(x[rows], a, rows) - x[rows + 1])
    for rows in starts[rank::world].split(BATCH):
        current = x[rows]
        for step in range(1, ROLLOUT + 1):
            current = model(current, a, rows + step - 1)
            record(step, current - x[rows + step])
    if world > 1:
        dist.all_reduce(sums)
    sums = sums.cpu().numpy()
    if not np.isfinite(sums).all():
        raise FloatingPointError("Non-finite one-step or rollout errors")
    return {"one_step": summarize(*sums[0], len(one), scale),
            "rollout": [{"step": i, **summarize(*sums[i], len(starts), scale)}
                        for i in range(1, ROLLOUT + 1)]}


def horizon(metrics):
    return metrics["rollout"][-1]["standardized_rmse"]


@torch.no_grad()
def benchmark(model, x, a, rows):
    times = []
    model.eval()
    for row in rows[:230].split(1):
        current = x[row]
        torch.cuda.synchronize()
        start = perf_counter()
        model(current, a, row)
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return np.percentile(times[30:], [50, 95]).tolist()


def fit(family, history, x, a, idx, stats):
    rank, world = shard()
    name = f"{family}_h{history}"
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    model = Dynamics(family, history, stats["delta_rms"]).to(x.device)
    ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(ddp.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train = idx["train"]["one_step"]
    generator = torch.Generator(device=x.device).manual_seed(SEED)
    normalizer = float(np.mean(stats["delta_rms"] ** 2))
    curve, best, updates = [], float("inf"), 0
    torch.cuda.synchronize()
    started = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        ddp.train()
        order = train[torch.randperm(len(train), device=x.device, generator=generator)]
        squared = torch.zeros((), device=x.device, dtype=torch.float64)
        for batch in order.split(BATCH):
            # DDP averages gradients. Scale the local sum by the actual global count.
            rows = batch[rank::world]
            if not len(rows):
                raise ValueError("Empty DDP shard")
            opt.zero_grad(set_to_none=True)
            error = ddp(x[rows], a, rows) - x[rows + 1]
            sse = error.square().sum()
            (sse * (world / (6 * len(batch) * normalizer))).backward()
            opt.step()
            updates += 1
            squared += sse.detach()
        dist.all_reduce(squared)
        val = evaluate(model, x, a, idx["validation"], stats["state_scale"])
        score = horizon(val)
        curve.append({"epoch": epoch, "train_online_rmse": (squared.item() / (6 * len(train))) ** 0.5,
                      "validation_rmse": val["one_step"]["standardized_rmse"], "validation_30": score})
        if rank == 0:
            print(name, curve[-1], flush=True)
        if score < best:
            best, best_epoch, validation = score, epoch, val
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - started
    model.load_state_dict(weights)
    vector = nn.utils.parameters_to_vector(model.parameters()).detach()
    ref = vector.clone()
    dist.broadcast(ref, src=0)
    local = {"rank": rank, "gpu": torch.cuda.get_device_name(), "device": torch.cuda.current_device(),
             "rows_per_epoch": len(train[rank::world]), "updates": updates,
             "identical": torch.equal(vector, ref), "fit_seconds": fit_seconds,
             "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
             "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    workers = [None] * world
    dist.all_gather_object(workers, local)
    if not all(w["identical"] and w["updates"] == updates > 0 for w in workers):
        raise RuntimeError("DDP verification failed")
    train_metrics = evaluate(model, x, a, idx["train"], stats["state_scale"])
    result = {"curve": curve, "epoch": best_epoch, "train": train_metrics, "validation": validation,
              "workers": workers, "parameters": vector.numel(), "family": family, "history": history}
    if rank == 0:
        result["single_step_ms_p50_p95"] = benchmark(model, x, a, idx["validation"]["one_step"])
    return result, weights


def plot(report, baseline):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for col, family in enumerate(FAMILIES):
        for h, color in zip(HISTORIES, ("C0", "C1"), strict=True):
            curve = report["candidates"][f"{family}_h{h}"]["curve"]
            for metric, style, label in (("train_online_rmse", "--", "Train"),
                                         ("validation_rmse", "-", "Val")):
                axes[0, col].plot([r["epoch"] for r in curve], [r[metric] for r in curve],
                                  style, color=color, label=f"{label} H={h}")
            axes[1, col].plot([r["epoch"] for r in curve], [r["validation_30"] for r in curve],
                              color=color, label=f"H={h}")
        axes[1, col].axhline(horizon(baseline["validation"]["8"]), ls=":", color="k", label="Ridge H=8")
        for row, title in enumerate(("one-step RMSE", "validation step 30 RMSE")):
            axes[row, col].set(title=f"{family.upper()} {title}", xlabel="Epoch")
            axes[row, col].legend()
    fig.savefig(OUT / "dynamics_learning.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    curves = {"Persistence": baseline["test"]["persistence"], "Ridge H=8": baseline["test"]["8"],
              **report["test"]}
    for name, values in curves.items():
        ax.plot(range(1, ROLLOUT + 1), [p["standardized_rmse"] for p in values["rollout"]], label=name)
    ax.set(title="Test rollout with recorded actions", xlabel="Step", ylabel="Standardized RMSE", yscale="log")
    ax.legend()
    fig.savefig(OUT / "dynamics_test.png", dpi=145)
    plt.close(fig)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count() != 2 or int(os.environ["WORLD_SIZE"]) != 2:
        raise RuntimeError("Select GPU T4 x2 in the Kaggle Draft Session")
    torch.cuda.set_device(rank)
    if "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected Tesla T4")
    dist.init_process_group("nccl")
    start = perf_counter()
    try:
        print(f"Worker {rank} training on {torch.cuda.get_device_name()} (cuda:{rank})", flush=True)
        x, a, idx, stats, cpu, _ = load_data(torch.device("cuda", rank))
        report = {"source_sha256": digest(Path(__file__)), "split_sha256": SPLIT_HASH,
                  "baseline_sha256": CPU_HASH, "windows": cpu["windows"], "inputs": cpu["inputs"],
                  "joint_names": cpu["joint_names"], "torch": str(torch.__version__), "numpy": np.__version__,
                  "cuda": torch.version.cuda, "settings": {"seed": SEED, "lr": LR, "weight_decay": WEIGHT_DECAY,
                  "batch": BATCH, "epochs": EPOCHS, "patience": PATIENCE, "histories": HISTORIES,
                  "horizon": ROLLOUT, "delta_rms": stats["delta_rms"].tolist()}, "candidates": {}, "test": {}}
        candidates = report["candidates"]
        winners = {}
        if rank == 0:
            OUT.mkdir(exist_ok=True, parents=True)
        for family in FAMILIES:
            for h in HISTORIES:
                key = f"{family}_h{h}"
                result, weights = fit(family, h, x, a, idx, stats)
                candidates[key] = result
                if family not in winners or horizon(result["validation"]) < horizon(candidates[winners[family][0]]["validation"]):
                    winners[family] = (key, weights)
                if rank == 0:
                    (OUT / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        locked = min(candidates, key=lambda k: horizon(candidates[k]["validation"]))
        report["best_neural_validation"] = locked
        report["locked"] = [k for k, _ in winners.values()]
        if rank == 0:
            print("Locked by validation step 30", report["locked"], "best", locked, flush=True)
        for key, weights in winners.values():
            choice = candidates[key]
            model = Dynamics(choice["family"], choice["history"], stats["delta_rms"]).to(x.device)
            model.load_state_dict(weights)
            report["test"][key] = evaluate(model, x, a, idx["test"], stats["state_scale"])
            if rank == 0:
                torch.save({"state_dict": weights, "family": choice["family"], "history": choice["history"],
                            "stats": {k: v.tolist() for k, v in stats.items()}, "split_sha256": SPLIT_HASH,
                            "source_sha256": report["source_sha256"], "epoch": choice["epoch"]}, OUT / f"{key}.pt")
        if rank == 0:
            report["seconds_before_plot"] = perf_counter() - start
            (OUT / "dynamics_gpu_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            plot(report, cpu)
            print("Test step 30 RMSE", {k: horizon(v) for k, v in report["test"].items()}, flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
