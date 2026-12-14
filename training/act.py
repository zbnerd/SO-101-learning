"""Single-GPU LeRobot ACT runner using a verified Kaggle input and durable checkpoints."""

import csv
from functools import wraps
import json
import os
from pathlib import Path
import shutil
import sys
import time

import checkpoint
from smoke_policy import compact_act, runtime_versions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
from persistent import mounted_dataset


class PauseTraining(Exception):
    pass


def deny_download(*_args, **_kwargs):
    raise RuntimeError("Dataset integrity error: a mounted LeRobot file is missing or unreadable.")


def train_stats(root, train_ids):
    import numpy as np
    import pyarrow.parquet as parquet
    from lerobot.datasets.compute_stats import aggregate_stats

    episodes = {}
    for file in sorted((root / "meta/episodes").rglob("*.parquet")):
        columns = parquet.ParquetFile(file).schema_arrow.names
        stat_keys = [key for key in columns if key.startswith("stats/")]
        if not stat_keys:
            raise RuntimeError("Dataset integrity error: per-episode statistics are required.")
        rows = parquet.read_table(file, columns=["episode_index", *stat_keys]).to_pylist()
        for row in rows:
            index = row["episode_index"]
            if index not in train_ids:
                continue
            if index in episodes:
                raise RuntimeError("Dataset integrity error: duplicate episode statistics.")
            stats = {}
            for key in stat_keys:
                _, feature, metric = key.split("/", 2)
                if row[key] is not None:
                    stats.setdefault(feature, {})[metric] = np.asarray(row[key])
            episodes[index] = stats
    if set(episodes) != train_ids:
        raise RuntimeError("Dataset integrity error: train episodes lack per-episode statistics.")
    return aggregate_stats([episodes[index] for index in sorted(episodes)])


def run(config, working):
    import torch
    from torch.nn.functional import interpolate
    from accelerate import Accelerator
    from huggingface_hub import HfApi
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import lerobot_train as trainer

    start = time.monotonic()
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("ACT requires one visible CUDA device inside the Kaggle T4 pair.")
    deadline = float(os.environ["SO101_DEADLINE"])
    dataset, train = config["dataset"], config["training"]
    smoke = config["profile"] == "smoke"
    if not smoke:
        repo = train["checkpoint_repo"]
        secret = os.environ.pop("HF_CHECKPOINT_TOKEN", None)
        if not secret:
            raise RuntimeError("Kaggle Secret HF_CHECKPOINT_TOKEN is unavailable.")
        api = HfApi(token=secret)
        checkpoint.private_repo(api, repo)
    root, manifest = mounted_dataset(dataset)
    episodes = dataset["episodes"]
    if max(i for group in episodes.values() for i in group) >= manifest["lerobot"]["total_episodes"]:
        raise ValueError("Episode split exceeds the verified dataset.")
    print(f"Using verified dataset at {root}", flush=True)
    stats = train_stats(root, set(episodes["train"]))
    LeRobotDataset.download = deny_download
    LeRobotDatasetMetadata.pull_from_repo = deny_download
    original_factory = trainer.make_dataset

    def use_train_stats(cfg):
        result = original_factory(cfg)
        result.meta.stats = stats
        return result

    trainer.make_dataset = use_train_stats
    dependencies = runtime_versions()
    lock = "act-smoke-requirements.txt" if smoke else "act-requirements.txt"
    identity = {
        "policy": "act",
        "dataset_sha256": dataset["manifest_sha256"],
        "episode_splits": episodes,
        "seed": train["seed"],
        "batch_size": train["batch_size"],
        "environment_lock": checkpoint.digest(Path("configs") / lock),
        "runtime": dependencies,
        "smoke_policy": smoke,
    }
    if time.monotonic() >= deadline - train["shutdown_margin"]:
        raise TimeoutError("Insufficient time for training after dataset verification.")

    previous_step = 0
    if "resume" in config:
        selection = config["resume"]
        original = (checkpoint.restore_output(selection, identity) if smoke
                    else checkpoint.restore(api, repo, selection, identity, Path("/kaggle/temp/hf")))
        cfg = TrainPipelineConfig.from_pretrained(original, cli_args=[])
        cfg.resume = True
        previous_step = selection["step"]
        sys.argv = [sys.argv[0], f"--config_path={original}"]
    else:
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id=dataset["repo_id"]),
            policy=compact_act() if smoke else ACTConfig(
                device="cuda", push_to_hub=False, chunk_size=20, n_action_steps=10,
                pretrained_backbone_weights=None,
            ),
        )
        sys.argv = [sys.argv[0]]
    cfg.dataset = DatasetConfig(repo_id=dataset["repo_id"], root=str(root), revision=dataset["revision"],
                                episodes=episodes["train"], video_backend="pyav", use_imagenet_stats=False)
    cfg.output_dir = Path("/kaggle/temp") / config["run_id"]
    cfg.steps, cfg.seed, cfg.batch_size = train["steps"], train["seed"], train["batch_size"]
    cfg.save_checkpoint, cfg.save_freq = True, train["save_freq"]
    cfg.eval_freq, cfg.num_workers = 0, 0
    cfg.log_freq = max(1, min(20, cfg.save_freq))
    cfg.wandb.enable = False
    cfg.policy.push_to_hub = False

    accelerator = Accelerator(step_scheduler_with_optimizer=False, mixed_precision="no")
    backward = accelerator.backward
    clip = accelerator.clip_grad_norm_

    def finite_backward(loss, *args, **kwargs):
        if not torch.isfinite(loss).all().item():
            raise FloatingPointError("Non-finite loss before optimizer update.")
        return backward(loss, *args, **kwargs)

    def finite_clip(*args, **kwargs):
        norm = clip(*args, **kwargs)
        if not torch.isfinite(norm).all().item():
            raise FloatingPointError("Non-finite gradient before optimizer update.")
        return norm

    accelerator.backward = finite_backward
    accelerator.clip_grad_norm_ = finite_clip
    update = trainer.update_policy
    save = trainer.save_checkpoint
    step = previous_step
    restored_optimizer = None
    load_training_state = trainer.load_training_state

    def verify_training_state(*args, **kwargs):
        nonlocal restored_optimizer
        loaded_step, optimizer, scheduler = load_training_state(*args, **kwargs)
        steps = [int(value["step"]) for value in optimizer.state.values() if "step" in value]
        if loaded_step != previous_step or not steps or max(steps) != previous_step:
            raise RuntimeError("LeRobot did not restore the expected Global Step and AdamW state.")
        restored_optimizer = {"global_step": loaded_step, "state_entries": len(optimizer.state),
                              "max_adamw_step": max(steps)}
        return loaded_step, optimizer, scheduler

    if previous_step:
        trainer.load_training_state = verify_training_state
    pause = False
    last = None

    with (working / "training.csv").open("w", newline="", buffering=1) as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(["step", "loss", "gradient_norm", "update_seconds"])

        @wraps(update)
        def track(metrics, policy, batch, *args, **kwargs):
            nonlocal step, pause
            if smoke:
                batch = {
                    name: interpolate(value, size=(64, 64), mode="bilinear", align_corners=False)
                    if name.startswith("observation.images.") else value for name, value in batch.items()
                }
            updated, details = update(metrics, policy, batch, *args, **kwargs)
            step += 1
            if step % cfg.log_freq == 0 or step == cfg.steps:
                csv_writer.writerow([step, updated.metrics["loss"].val, updated.metrics["grad_norm"].val,
                                     updated.metrics["update_s"].val])
            pause = step < cfg.steps and time.monotonic() >= deadline - train["shutdown_margin"]
            if pause:
                cfg.save_freq = 1
            return updated, details

        @wraps(save)
        def durable_save(**kwargs):
            nonlocal last
            directory = kwargs["checkpoint_dir"]
            save(**kwargs)
            saved = (checkpoint.save_output(directory, working, kwargs["step"], identity) if smoke
                     else checkpoint.save(api, repo, directory, config["run_id"], kwargs["step"], identity))
            working.joinpath("checkpoint.json").write_text(json.dumps(saved, indent=2) + "\n")
            print("CHECKPOINT " + json.dumps(saved), flush=True)
            if last:
                shutil.rmtree(last)
            last = directory
            if pause:
                raise PauseTraining

        trainer.update_policy, trainer.save_checkpoint = track, durable_save
        try:
            trainer.train(cfg, accelerator=accelerator)
        except PauseTraining:
            accelerator.end_training()

    working.joinpath("metrics.json").write_text(json.dumps({
        "status": "paused" if pause else "pass", "step": step, "resumed_from_step": previous_step,
        "restored_optimizer": restored_optimizer, "dataset_sha256": dataset["manifest_sha256"],
        "resumed_checkpoint_revision": config.get("resume", {}).get("revision"),
        "resumed_checkpoint_manifest": config.get("resume", {}).get("manifest_sha256"),
        "resumed_checkpoint_kernel": config.get("resume", {}).get("kernel"),
        "runtime": dependencies, "training_time_s": time.monotonic() - start,
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
