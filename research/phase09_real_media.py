"""Pinned LeRobot v3 media. Read-only sample first, only absent MP4s from HF."""

import hashlib
import json
from pathlib import Path
import shutil
import time

import requests

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
REVISION = "4ab389c6f485606b44f48c01a6ab7db1906d1feb"
if SPEC["revision"] != REVISION or SPEC["repo"] != "5hadytru/so101_bench_real":
    raise ValueError("Unexpected media manifest")
MEDIA = {p: tuple(v) for p, v in SPEC["files"].items() if p.startswith("videos/") and p.endswith(".mp4")}
ROOT = Path("/kaggle/input/datasets/geekdele/so101-bench-real-sample/so101_bench_sample")
PARTS = 4
RESERVE = 512 << 20


def _check(path, rel):
    size, sha = SPEC["files"][rel]
    if path.stat().st_size != size:
        raise ValueError(f"Incomplete file {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise ValueError(f"Source mismatch {path}")
    return path


def verify_inputs(root):
    """Reject mixed revisions before linking imported videos to physical actions."""
    root = Path(root)
    for rel in SPEC["files"]:
        if rel.endswith(".parquet") or (root/rel).is_file():
            _check(root/rel, rel)
    info = json.loads((root/"meta/info.json").read_text())
    if (info["fps"], info["total_episodes"], info["total_frames"]) != (30, 4367, 2465943):
        raise ValueError("Unexpected LeRobot version")
    return info


def acquire(root, rel, dest):
    """Return an existing verified source or atomically cache one absent video at dest."""
    rel, dest = str(rel), Path(dest)
    size, _ = MEDIA[rel]
    for path in (Path(root)/rel, dest):
        if path.exists():
            return _check(path, rel)
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_name(dest.name + ".part")
    url = f"https://huggingface.co/datasets/{SPEC['repo']}/resolve/{REVISION}/{rel}"
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            break
        if shutil.disk_usage(dest.parent).free < size - offset + RESERVE:
            raise OSError(f"Insufficient free space for {rel}")
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                code = response.status_code
                if code in (500, 502, 503, 504):
                    raise requests.ConnectionError(f"HF {code} on {rel}")
                if code == 429:
                    raise RuntimeError(f"HF rate limit at {rel}, stop and resume later")
                if code == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                        raise ValueError(f"Invalid resume offset for {rel}")
                elif code == 200:
                    offset = 0
                else:
                    raise RuntimeError(f"HF status {code} on {rel}")
                with part.open("ab" if offset else "wb") as out:
                    for chunk in response.iter_content(2 << 20):
                        out.write(chunk)
                        if out.tell() > size:
                            raise ValueError(f"Unexpected file length for {rel}")
            if part.stat().st_size == size:
                break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 3:
                raise RuntimeError(f"Unfinished transfer {rel}") from None
        time.sleep(2 ** (attempt + 1))
    _check(part, rel)
    part.replace(dest)
    return dest


def groups(root, log_input=False):
    """Keep temporally adjacent views together, assigning each MP4 to one output."""
    import pyarrow.parquet as pq

    info = json.loads((root/"meta/info.json").read_text())
    cameras = ("observation.images.overhead", "observation.images.wrist")
    cols = ["episode_index"] + [f"videos/{v}/{k}_index" for v in cameras for k in ("chunk", "file")]
    records = pq.read_table(root/"meta/episodes", columns=cols+["length"]).to_pylist()
    if len(records) != info["total_episodes"]:
        raise ValueError("Unexpected metadata length")
    if log_input:
        tasks = pq.read_table(root/"meta/tasks.parquet")
        print("Task schema", tasks.column_names, tasks.num_rows, flush=True)
        print(tasks.slice(0, 1).to_pandas().to_string(), flush=True)
        ids = [row["episode_index"] for row in records]
        print("Episode range", min(ids), max(ids), len(set(ids)), flush=True)
        from collections import Counter
        counts, frames = Counter(), Counter()
    pending = {}
    for row in sorted(records, key=lambda r: r["episode_index"]):
        pair = []
        for view in cameras:
            chunk, file = (row[f"videos/{view}/{key}_index"] for key in ("chunk", "file"))
            if chunk is None or file is None:
                pair.append("no_index")
                continue
            rel = info["video_path"].format(video_key=view, chunk_index=int(chunk), file_index=int(file))
            if not (root/rel).is_file():
                pending[rel] = MEDIA[rel][0]
                pair.append("missing")
            else:
                pair.append("present")
        if log_input:
            counts[tuple(pair)] += 1
            frames[tuple(pair)] += row["length"]
    if log_input:
        for pair in counts:
            print("overhead/wrist", pair, counts[pair], "episodes", frames[pair], "frames", flush=True)
    if set(pending) != {rel for rel in MEDIA if not (root/rel).is_file()}:
        raise ValueError("Episode references differ from pinned media inventory")
    total = sum(pending.values())
    bins = [[] for _ in range(PARTS)]
    used = 0
    for name, size in pending.items():
        bins[(2*used+size)*PARTS // (2*total)].append(name)
        used += size
    return bins


def export(index):
    if not 1 <= index <= PARTS:
        raise ValueError(index)
    verify_inputs(ROOT)
    names = groups(ROOT, log_input=index == 1)[index-1]
    out = Path("/kaggle/working/real_media")
    out.mkdir(exist_ok=True)
    total = sum(MEDIA[n][0] for n in names)
    need = sum(MEDIA[n][0] for n in names if not (out/n).is_file())
    if total > 16_000_000_000 or shutil.disk_usage(out).free < need + RESERVE:
        raise OSError(f"Insufficient export capacity for part {index}, {need} bytes required")
    print(f"Part {index} of {PARTS}, {len(names)} missing videos, {total:,} bytes", flush=True)
    result = dict(revision=REVISION, shard=index, bytes=total, files={})
    for i, name in enumerate(names, 1):
        path = acquire(ROOT, name, out/name)
        result["files"][name] = MEDIA[name]
        print(f"{i}/{len(names)} {path} verified", flush=True)
    receipt = out/f"media_{index:02d}.json"
    receipt.write_text(json.dumps(result, indent=2)+"\n")
    print("Verified", receipt, flush=True)
