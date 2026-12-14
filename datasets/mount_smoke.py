"""Read the mounted LeRobot v3 dataset with internet disabled in a fresh Kaggle job."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

from persistent import mounted_dataset

CAMERAS = ("observation.images.front", "observation.images.wrist")


def run(dataset):
    import pyarrow
    import pyarrow.parquet as parquet

    root, manifest = mounted_dataset(dataset)
    read_only = bool(os.statvfs(root).f_flag & os.ST_RDONLY) or not os.access(root, os.W_OK)
    if not read_only:
        raise RuntimeError("Kaggle dataset input is not mounted read-only.")
    meta = json.loads((root / "meta/info.json").read_text())
    if meta["codebase_version"] != "v3.0" or meta["fps"] != 30:
        raise RuntimeError("Unexpected LeRobot format or FPS.")
    features = meta["features"]
    for name in ("action", "observation.state"):
        if features[name]["shape"] != [6] or features[name]["dtype"] != "float32":
            raise RuntimeError(f"Unexpected SO-101 feature shape: {name}")
    file = next((root / "data").rglob("*.parquet"))
    batch = next(parquet.ParquetFile(file).iter_batches(batch_size=1,
            columns=["action", "observation.state", "episode_index", "timestamp"])).to_pylist()[0]
    for name in ("action", "observation.state"):
        if len(batch[name]) != 6 or not all(math.isfinite(value) for value in batch[name]):
            raise RuntimeError(f"Invalid data sample: {name}")
    cameras = {}
    for name in CAMERAS:
        file = next((root / "videos" / name).rglob("*.mp4"))
        shape = features[name]["shape"]
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(file), "-frames:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
            capture_output=True, timeout=30, check=False,
        )
        if result.returncode or shape[2] != 3 or len(result.stdout) != math.prod(shape):
            raise RuntimeError(f"Could not decode the declared video format: {name}")
        cameras[name] = shape
    return {"status": "pass", "read_only_input": True, "internet_enabled": False,
            "dataset_sha256": dataset["manifest_sha256"], "total_bytes": manifest["total_bytes"],
            "files_verified": len(manifest["files"]), "episode_count": meta["total_episodes"],
            "sample_episode": batch["episode_index"], "sample_camera_shapes": cameras,
            "lerobot_format": meta["codebase_version"], "pyarrow": pyarrow.__version__}


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    metrics = run(config["dataset"])
    Path(sys.argv[2]).joinpath("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
