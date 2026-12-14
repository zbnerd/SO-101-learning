"""Validate inputs before any Kaggle submission."""

import posixpath
import re

from common import BUDGET, DEFAULTS, RUN_ID, SHA, SHA256, SLUG, HarnessError

PROFILES = {
    "phase0": {"smoke", "simulation"},
    "act_train": {"smoke", "train_small", "train_medium", "train_full"},
    "dataset_sync": {"dataset_sync"},
    "dataset_mount": {"dataset_sync"},
}


def integer(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise HarnessError(f"{label} must be an integer between {minimum} and {maximum}.")
    return value


def keys(obj, required, optional=()):
    if not isinstance(obj, dict) or set(required) - obj.keys() or obj.keys() - set(required) - set(optional):
        raise HarnessError(f"Invalid configuration. Expected {', '.join(required)}"
                           f" with optional fields {', '.join(optional) or 'none'}.")


def episode_splits(splits):
    keys(splits, ("train", "validation", "test"))
    seen = set()
    for name, episodes in splits.items():
        if (not isinstance(episodes, list) or not episodes
                or any(type(i) is not int or i < 0 for i in episodes)
                or len(set(episodes)) != len(episodes) or seen.intersection(episodes)):
            raise HarnessError(f"{name} episode IDs must be nonempty, unique and disjoint.")
        seen.update(episodes)


def validate(config):
    kind, profile = config["kind"], config["profile"]
    if kind not in PROFILES or profile not in PROFILES[kind]:
        raise HarnessError("Unsupported workload or timeout profile.")
    if not RUN_ID.fullmatch(config["run_id"]):
        raise HarnessError("Invalid run ID.")
    extra = {"phase0": ("simulation",), "act_train": ("dataset", "training"),
             "dataset_sync": ("dataset",), "dataset_mount": ("dataset",)}[kind]
    keys(config, ("kind", "profile", "run_id", "timeout_seconds", *extra),
         ("resume",) if kind == "act_train" else ())
    minimum = 60
    if kind == "act_train":
        margin = "smoke_checkpoint_shutdown_margin_seconds" if profile == "smoke" else "checkpoint_shutdown_margin_seconds"
        minimum = DEFAULTS[margin] + 60
    maximum = BUDGET["timeouts_seconds"][profile]
    if kind in {"phase0", "act_train"}:
        maximum = min(maximum, 21600)
    if kind == "phase0" or profile == "smoke":
        maximum = min(maximum, 600)
    integer(config["timeout_seconds"], minimum, maximum, "timeout_seconds")
    if kind == "phase0":
        sim = config["simulation"]
        keys(sim, ("repo_id", "revision", "seeds", "steps", "height", "width", "fps"))
        if not SLUG.fullmatch(sim["repo_id"]) or not SHA.fullmatch(sim["revision"]):
            raise HarnessError("Simulator must identify a pinned Hub repository.")
        seeds = sim["seeds"]
        if (not isinstance(seeds, list) or not 1 <= len(seeds) <= 8
                or any(type(i) is not int or not 0 <= i < 2**32 for i in seeds)
                or len(set(seeds)) != len(seeds)):
            raise HarnessError("Use one to eight unique uint32 seeds.")
        integer(sim["steps"], 12, 180, "steps")
        integer(sim["height"], 64, 480, "height")
        integer(sim["width"], 64, 640, "width")
        integer(sim["fps"], 10, 60, "fps")
    if kind == "dataset_sync":
        ds = config["dataset"]
        keys(ds, ("name", "repo_id", "revision", "license", "max_bytes"))
        if (not RUN_ID.fullmatch(ds["name"]) or not SLUG.fullmatch(ds["repo_id"])
                or not SHA.fullmatch(ds["revision"]) or ds["license"] != "apache-2.0"):
            raise HarnessError("CPU dataset sync requires a pinned Apache-2.0 dataset.")
        integer(ds["max_bytes"], 1, BUDGET["max_notebook_output_bytes"], "dataset.max_bytes")
    if kind in {"dataset_mount", "act_train"}:
        ds = config["dataset"]
        keys(ds, ("name", "manifest_sha256", "episodes") if kind == "act_train" else ("name", "manifest_sha256"))
        if not RUN_ID.fullmatch(ds["name"]) or not SHA256.fullmatch(ds["manifest_sha256"]):
            raise HarnessError("A verified persistent dataset manifest is required.")
    if kind == "act_train":
        episode_splits(ds["episodes"])
        train = config["training"]
        fields = ("steps", "save_freq", "batch_size", "seed")
        if profile == "smoke":
            keys(train, fields)
        else:
            keys(train, ("checkpoint_repo", *fields))
            if not SLUG.fullmatch(train["checkpoint_repo"]):
                raise HarnessError("ACT requires a private Hugging Face model repo for checkpoints.")
        integer(train["steps"], 1, 10_000_000, "steps")
        integer(train["save_freq"], 1, train["steps"], "save_freq")
        integer(train["batch_size"], 1, 64, "batch_size")
        integer(train["seed"], 0, 2**32 - 1, "seed")
        if "resume" in config:
            resume = config["resume"]
            if profile == "smoke":
                keys(resume, ("kernel", "manifest_sha256", "step"))
                target = re.escape(DEFAULTS["gpu_kernel"]) + r"/[1-9][0-9]*"
                if not re.fullmatch(target, resume["kernel"]) or not SHA256.fullmatch(resume["manifest_sha256"]):
                    raise HarnessError("Smoke restore requires the exact private Kaggle checkpoint version and hash.")
            else:
                keys(resume, ("revision", "prefix", "step"))
                prefix = resume["prefix"]
                if (not SHA.fullmatch(resume["revision"])
                        or not prefix.startswith("runs/")
                        or posixpath.normpath(prefix) != prefix
                        or any(not RUN_ID.fullmatch(part) for part in prefix.split("/"))
                        or len(prefix.split("/")) != 3):
                    raise HarnessError("Resume requires a pinned checkpoint commit and a valid prefix.")
            integer(resume["step"], 1, train["steps"] - 1, "resume.step")

        if profile == "smoke":
            resume_step = config.get("resume", {}).get("step", 0)
            if (resume_step, train["steps"], train["save_freq"]) not in {(0, 100, 100), (100, 101, 1)}:
                raise HarnessError("Phase 0 ACT requires 100 steps with a final checkpoint or exactly one resumed step.")
