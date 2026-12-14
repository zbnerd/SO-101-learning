"""Phase 3. Train and compare distributed joint-state autoencoders on Kaggle."""

from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from phase01_pca import DEFAULT_ROOT, digest, read_states, resolve_root

OUTPUT = Path("/kaggle/working/phase03")
SPLIT_HASH = "f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd"
LATENT_DIMS = (2, 3, 4, 5)
LOCAL_BATCH = 4096
EPOCHS = 14
PATIENCE = 4
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
VALIDATION_TARGET = 0.25
SEED = 42


class Autoencoder(nn.Module):
    def __init__(self, k, nonlinear):
        super().__init__()
        activation = nn.SiLU if nonlinear else nn.Identity
        self.encoder = nn.Sequential(nn.Linear(6, 64), activation(), nn.Linear(64, 32),
                                     activation(), nn.Linear(32, k))
        self.decoder = nn.Sequential(nn.Linear(k, 32), activation(), nn.Linear(32, 64),
                                     activation(), nn.Linear(64, 6))

    def forward(self, standardized):
        return self.decoder(self.encoder(standardized))


def load_data(device):
    matches = [path for path in Path("/kaggle/input").rglob("episode_split.json") if digest(path) == SPLIT_HASH]
    if len(matches) != 1:
        raise ValueError("Exactly one verified Phase 1 split must be mounted")
    manifest_path = matches[0]
    split = json.loads(manifest_path.read_text())
    root = resolve_root(DEFAULT_ROOT)
    for path, value in split["input_hashes"].items():
        if digest(root / path) != value:
            raise ValueError(f"Mounted input does not match Phase 1: {path}")
    with np.load(manifest_path.with_name("pca_parameters.npz")) as parameters:
        pca = {key: parameters[key] for key in parameters.files}
    states, episodes = read_states(sorted((root / "data").rglob("*.parquet")))
    tensors = {}
    for name, ids in split["episode_ids"].items():
        frames = states[np.isin(episodes, ids)]
        if len(frames) != split["counts"][name]["frames"]:
            raise ValueError(f"Frame count does not match split manifest for {name}")
        standardized = ((frames - pca["input_mean"]) / pca["input_scale"]).astype(np.float32)
        tensors[name] = torch.from_numpy(standardized).to(device)
    return tensors, pca


@torch.inference_mode()
def reconstruction(predict, tensor, rank, world):
    device = tensor.device
    squared = torch.zeros(6, device=device, dtype=torch.float64)
    shard = tensor[rank::world]
    for block in shard.split(LOCAL_BATCH):
        difference = predict(block) - block
        squared += difference.square().sum(dim=0, dtype=torch.float64)
    dist.all_reduce(squared)
    mse = (squared / len(tensor)).cpu().numpy()
    return {"rmse": float(np.sqrt(mse.mean())), "joint_standardized_rmse": np.sqrt(mse).tolist()}


def fit(data, k, nonlinear, device, rank, world):
    torch.manual_seed(SEED + k)
    torch.cuda.reset_peak_memory_stats(device)
    model = Autoencoder(k, nonlinear).to(device)
    distributed = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(distributed.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    training = data["train"]
    if len(training) % world:
        raise ValueError("Train frame count must be divisible by world size for disjoint equal shards")
    generator = torch.Generator().manual_seed(SEED)
    history, best_weights = [], None
    best_rmse, stale, rank_updates = float("inf"), 0, 0
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        distributed.train()
        shuffle = torch.randperm(len(training), generator=generator)[rank::world].to(device)
        squared = torch.zeros((), device=device, dtype=torch.float64)
        for indices in shuffle.split(LOCAL_BATCH):
            batch = training[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(distributed(batch), batch)
            loss.backward()
            optimizer.step()
            squared += loss.detach() * batch.numel()
            rank_updates += 1
        dist.all_reduce(squared)
        distributed.eval()
        value = reconstruction(model, data["validation"], rank, world)["rmse"]
        train_rmse = float((squared / training.numel()).sqrt().item())
        if not np.isfinite(value) or not np.isfinite(train_rmse):
            raise ValueError(f"Nonfinite loss for latent dimension {k}")
        history.append({"epoch": epoch, "train_online_rmse": train_rmse, "validation_rmse": value})
        if value < best_rmse - 0.0001:
            best_rmse = value
            best_epoch = epoch
            best_weights = {name: weight.detach().clone() for name, weight in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if rank == 0:
            print(f"k={k} nonlinear={nonlinear} epoch={epoch} train={train_rmse:.6f} validation={value:.6f}", flush=True)
        if stale >= PATIENCE:
            break
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    model.load_state_dict(best_weights)
    local = torch.tensor([rank, rank_updates, len(training) // world, torch.cuda.max_memory_allocated(device)],
                         dtype=torch.int64, device=device)
    workers = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(workers, local)
    vector = nn.utils.parameters_to_vector(model.parameters()).detach()
    gathered = [torch.empty_like(vector) for _ in range(world)]
    dist.all_gather(gathered, vector)
    if any(not torch.equal(gathered[0], replica) for replica in gathered[1:]):
        raise ValueError("Distributed weights differ across workers")
    train = reconstruction(model, training, rank, world)
    return model, {
        "k": k, "nonlinear": nonlinear, "history": history, "best_epoch": best_epoch,
        "validation_rmse": best_rmse, "train_rmse_at_checkpoint": train["rmse"], "fit_seconds": elapsed,
        "parameter_count": vector.numel(),
        "workers": [dict(zip(("rank", "optimizer_steps", "unique_train_rows_per_epoch", "peak_bytes"),
                             item.cpu().tolist())) for item in workers],
        "identical_parameters_across_workers": True,
    }


def pca_predictor(pca, k, device):
    center = torch.as_tensor(pca["pca_mean"], dtype=torch.float32, device=device)
    axes = torch.as_tensor(pca["components"][:k], dtype=torch.float32, device=device)
    return lambda block: ((block - center) @ axes.T) @ axes + center


@torch.inference_mode()
def latency(model, tensor, device):
    sample = tensor[:1]
    timings = []
    for iteration in range(220):
        torch.cuda.synchronize(device)
        start = perf_counter()
        model(sample)
        torch.cuda.synchronize(device)
        if iteration >= 20:
            timings.append((perf_counter() - start) * 1000)
    return np.percentile(timings, [50, 95]).tolist()


@torch.inference_mode()
def latent_clustering(model, pca, data, k):
    rng = np.random.default_rng(SEED)
    train = data["train"][rng.choice(len(data["train"]), 8000, replace=False)]
    validation = data["validation"][rng.choice(len(data["validation"]), 1200, replace=False)]
    state_geometry = validation.cpu().numpy()
    center, axes = pca["pca_mean"], pca["components"][:k]
    representations = {
        "autoencoder": (model.encoder(train).cpu().numpy(), model.encoder(validation).cpu().numpy()),
        "pca": ((train.cpu().numpy() - center) @ axes.T, (state_geometry - center) @ axes.T),
    }
    with threadpool_limits(limits=2):
        return {
            name: float(silhouette_score(state_geometry, KMeans(n_clusters=2, n_init=10,
                                                                 random_state=SEED).fit(a).predict(b)))
            for name, (a, b) in representations.items()
        }


def graph(trials, linear, pca_validation, chosen):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for row in [*trials, linear]:
        label = f"{'AE' if row['nonlinear'] else 'Linear'} k={row['k']}"
        epochs = [item["epoch"] for item in row["history"]]
        axes[0].plot(epochs, [item["validation_rmse"] for item in row["history"]], label=label)
        if row["k"] == chosen and row["nonlinear"]:
            axes[0].plot(epochs, [item["train_online_rmse"] for item in row["history"]], "--", label=f"AE k={chosen} Train")
    axes[0].set(xlabel="Epoch", ylabel="Standardized RMSE", title="Learning curves")
    axes[0].legend(fontsize=8)
    axes[1].plot(LATENT_DIMS, [pca_validation[k] for k in LATENT_DIMS], "o-", label="PCA")
    axes[1].plot(LATENT_DIMS, [row["validation_rmse"] for row in trials], "o-", label="Nonlinear AE")
    axes[1].axhline(VALIDATION_TARGET, color="gray", linestyle=":", label="Validation target")
    axes[1].set(xlabel="Latent dimensions", ylabel="Validation RMSE", xticks=LATENT_DIMS, title="Compression")
    axes[1].legend()
    fig.savefig(OUTPUT / "autoencoder_curves.png", dpi=150)
    plt.close(fig)


def main():
    start = perf_counter()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 2 or torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError(f"Expected two allocated NVIDIA T4 GPUs; got {torch.cuda.device_count()} GPUs and {world} workers")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    print(f"Worker {rank} training on {torch.cuda.get_device_name(device)} ({device})", flush=True)
    dist.init_process_group("nccl")
    try:
        data, pca = load_data(device)
        fitted = [fit(data, k, True, device, rank, world) for k in LATENT_DIMS]
        meets_target = [item for item in fitted if item[1]["validation_rmse"] <= VALIDATION_TARGET]
        selected, selected_record = meets_target[0] if meets_target else min(fitted, key=lambda item: item[1]["validation_rmse"])
        k = selected_record["k"]
        linear, linear_record = fit(data, k, False, device, rank, world)
        pca_validation = {dim: reconstruction(pca_predictor(pca, dim, device), data["validation"], rank, world)["rmse"]
                          for dim in LATENT_DIMS}
        comparison = {"autoencoder": selected, "pca_same_k": pca_predictor(pca, k, device),
                      "linear_same_k": linear, "pca_phase01": pca_predictor(pca, int(pca["selected_k"]), device)}
        test = {name: reconstruction(method, data["test"], rank, world) for name, method in comparison.items()}
        if rank == 0:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            for name, result in test.items():
                result["joint_raw_rmse"] = (pca["input_scale"] * result["joint_standardized_rmse"]).tolist()
                result["gpu_forward_p50_p95_ms"] = latency(comparison[name], data["test"], device)
            clustering = latent_clustering(selected, pca, data, k)
            with Path(__file__).open("rb") as stream:
                source_hash = file_digest(stream, "sha256").hexdigest()
            trials = [record for _, record in fitted]
            result = {
                "split_sha256": SPLIT_HASH, "source_sha256": source_hash, "torch": torch.__version__,
                "cuda": torch.version.cuda, "gpu_devices": [torch.cuda.get_device_name(i) for i in range(world)],
                "frames": {name: len(tensor) for name, tensor in data.items()}, "seed": SEED,
                "global_batch": LOCAL_BATCH * world, "optimizer": "AdamW", "lr": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY, "max_epochs": EPOCHS, "patience": PATIENCE,
                "selected_k": k, "validation_target": VALIDATION_TARGET, "pca_validation": pca_validation,
                "autoencoders": trials, "linear_ablation": linear_record, "test": test,
                "latent_clustering_validation": clustering, "total_seconds": perf_counter() - start,
            }
            (OUTPUT / "autoencoder_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            graph(trials, linear_record, pca_validation, k)
            torch.save({"state_dict": selected.state_dict(), "latent_dim": k, "nonlinear": True,
                        "scaler_mean": torch.tensor(pca["input_mean"]), "scaler_scale": torch.tensor(pca["input_scale"]),
                        "split_sha256": SPLIT_HASH}, OUTPUT / "autoencoder.pt")
            print(f"Locked latent dimension {k}; test metrics {test}", flush=True)
        dist.barrier(device_ids=[rank])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
