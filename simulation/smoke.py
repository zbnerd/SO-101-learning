"""Verify the pinned SO-101 environment without loading a dataset or a policy."""

import argparse
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def run(config, output):
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0")
    from huggingface_hub import snapshot_download
    import numpy as np

    sim = config["simulation"]
    snapshot = snapshot_download(
        repo_id=sim["repo_id"],
        revision=sim["revision"],
        allow_patterns=["env.py", "*.xml", "robotstudio_so101/assets/*.stl", "textures/*"],
        token=False,
        max_workers=4,
    )
    sys.path.insert(0, snapshot)
    from env import SO101Env

    env = SO101Env(
        fps=sim["fps"], episode_length=sim["steps"],
        observation_width=sim["width"], observation_height=sim["height"],
    )

    def check_observation(obs):
        if not env.observation_space.contains(obs) or not np.isfinite(obs["agent_pos"]).all():
            raise RuntimeError("Invalid observation or joint state")

    episodes = []
    try:
        for seed in sim["seeds"]:
            start = perf_counter()
            obs, _ = env.reset(seed=seed)
            check_observation(obs)
            initial = obs["agent_pos"].copy()
            if set(obs["pixels"]) != {"front", "wrist"}:
                raise RuntimeError("Expected front and wrist cameras")
            cameras = {}
            for camera, frame in obs["pixels"].items():
                if np.ptp(frame) == 0:
                    raise RuntimeError(f"Blank image from camera {camera}")
                np.save(output / f"{camera}-{seed}.npy", frame, allow_pickle=False)
                cameras[camera] = list(frame.shape)

            for step in range(sim["steps"]):
                action = initial.copy()
                action[0] += 10 * np.sin(2 * np.pi * (step + 1) / sim["steps"])
                action = np.clip(action, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, info = env.step(action)
                check_observation(obs)
                if not np.isfinite(reward):
                    raise RuntimeError("Non-finite reward")
                if terminated or truncated:
                    break
            if step + 1 != sim["steps"] or not truncated:
                raise RuntimeError(f"Smoke rollout stopped unexpectedly at step {step + 1}")
            if np.max(np.abs(obs["agent_pos"] - initial)) <= 0.1:
                raise RuntimeError("The commanded joint movement was not observed")
            episode = {
                "seed": seed,
                "steps": step + 1,
                "sim_duration_s": (step + 1) / sim["fps"],
                "wall_duration_s": perf_counter() - start,
                "camera_shapes": cameras,
                "truncated": bool(truncated),
                "is_success": bool(info["is_success"]),
            }
            episodes.append(episode)
            print(json.dumps(episode), flush=True)
    finally:
        env.close()

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    ) if shutil.which("nvidia-smi") else None
    return {
        "status": "pass",
        "kind": config["kind"],
        "run_id": config["run_id"],
        "backend": os.environ["MUJOCO_GL"],
        "python": sys.version.split()[0],
        "gpu_inventory": gpu.stdout.splitlines() if gpu and gpu.returncode == 0 else [],
        "packages": {name: importlib.metadata.version(name)
                     for name in ("mujoco", "gymnasium", "huggingface-hub", "numpy")},
        "simulator_revision": sim["revision"],
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.joinpath("metrics.json").exists():
        parser.error("This output directory already contains metrics. Use a new directory.")
    metrics = run(config, args.output)
    args.output.joinpath("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
