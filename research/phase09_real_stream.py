"""LeRobot v3. Small joint tables and one pair of disk-backed video streams at a time."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from phase09_real_media import ROOT as SAMPLE, MEDIA, acquire, verify_inputs

ROOT = Path(os.environ.get("REAL4367_ROOT", SAMPLE))

N, COUNT, VIEWS = 2465943, 4367, ("overhead", "wrist")
SIZE = (96, 128, 3)
BLOCK = 8192
LIMIT = .5 / 30


def read_rows(root=ROOT):
    info = verify_inputs(root)
    state, action = "observation.state", "action"
    names = info["features"][state]["names"]
    assert names == info["features"][action]["names"] and names[-1] == "gripper.pos"
    tasks = pq.read_table(root/"meta/tasks.parquet").to_pandas()
    texts = tasks["task"] if "task" in tasks else tasks.index
    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Expected task instructions in task column or index")
    vocab = dict(zip(map(int, tasks["task_index"]), texts, strict=True))
    assert set(vocab) == set(range(info["total_tasks"])) and len(vocab) == len(tasks)
    cols = ["episode_index", "frame_index", "timestamp", "task_index", state, action]
    data = pq.read_table(root/"data", columns=cols)
    ep, fr, stamp, tid = (data[c].to_numpy() for c in cols[:4])
    order = np.lexsort((fr, ep))
    ep, fr, stamp, tid = (a[order] for a in (ep, fr, stamp, tid))
    assert len(ep) == N and set(np.unique(tid)) <= vocab.keys()
    def joints(key):
        assert pc.all(pc.equal(pc.list_value_length(data[key]), 6)).as_py()
        matrix = pc.list_flatten(data[key]).to_numpy().reshape(N, 6)[order]
        assert np.isfinite(matrix).all()
        return matrix.astype(np.float32, copy=False)
    q, a = joints(state), joints(action)
    del data, order
    starts = np.r_[0, np.flatnonzero(np.diff(ep))+1]
    sizes = np.diff(np.r_[starts, N])
    if len(starts) != COUNT or not np.array_equal(fr, np.arange(N)-np.repeat(starts, sizes)):
        raise ValueError("Missing episode or frame")
    assert np.max(np.abs(stamp.astype(float)-fr/30)) < LIMIT
    prefixes = ["videos/observation.images."+v+"/" for v in VIEWS]
    cols = ["episode_index", "length"] + [p+s for p in prefixes for s in
                                         ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    episodes = pq.read_table(root/"meta/episodes", columns=cols).sort_by("episode_index").to_pylist()
    assert len(episodes) == COUNT
    sources = []
    last = defaultdict(int)
    for row, i, n in zip(episodes, starts, sizes, strict=True):
        assert row["episode_index"] == ep[i] and row["length"] == n
        pair = []
        for v, p in zip(VIEWS, prefixes):
            chunk, f = row[p+"chunk_index"], row[p+"file_index"]
            if chunk is None and f is None:
                pair.append(None)
                continue
            path = info["video_path"].format(video_key="observation.images."+v,
                                             chunk_index=int(chunk), file_index=int(f))
            t0, end = row[p+"from_timestamp"], row[p+"to_timestamp"]
            j = round(30*t0)
            if path not in MEDIA or j < last[path] or abs(end-t0-n/30) >= LIMIT:
                raise ValueError((path, i, j, n, t0, end, last[path]))
            last[path] = j+n
            pair.append((path, j, t0))
        sources.append(pair)
    views = np.array([[s is not None for s in pair] for pair in sources], bool)
    # Whole episodes per block. Shuffle frames within a block without rereading videos.
    spans, begin = [], 0
    for k, i in enumerate(starts):
        if i-starts[begin] >= BLOCK:
            spans.append((begin, k))
            begin = k
    spans.append((begin, COUNT))
    return dict(q=q, a=a, tid=tid, stamp=stamp, vocab=vocab, ep=ep[starts], names=names, lengths=last,
                starts=np.r_[starts, N], sizes=sizes, sources=sources, views=views, spans=spans)


def tensors(rows, i, j):
    lo, hi = rows["starts"][[i, j]]
    current = np.arange(lo, hi)
    sizes = rows["sizes"][i:j]
    first = np.repeat(rows["starts"][i:j], sizes)
    end = first + np.repeat(sizes, sizes) - 1
    q = rows["q"][lo:hi]
    x = np.concatenate([q]+[q-rows["q"][np.maximum(first, current-d)] for d in range(1, 9)], 1)
    future = current[:, None] + np.arange(8)
    y = rows["a"][np.minimum(future, end[:, None])] - q[:, None]
    return x, y, future <= end[:, None], rows["tid"][lo:hi], np.repeat(rows["views"][i:j], sizes, axis=0)


def statistics(rows):
    sums, sq = 0, 0
    for i, j in rows["spans"]:
        x, y = tensors(rows, i, j)[:2]
        a = rows["a"][slice(*rows["starts"][[i, j]])]
        vals = np.column_stack([x, a, y[:, 0]]).astype(np.float64)
        sums, sq = sums + vals.sum(0), sq + np.square(vals).sum(0)
    mean = sums/N
    sd = np.sqrt(np.maximum(sq/N - mean**2, 1e-12))
    scale = sd[54:60]
    return dict(mean=mean[:54], sd=sd[:54], action_sd=scale, diff_mean=mean[60:]/scale,
                diff_sd=sd[60:]/scale, rgb_mean=np.full((1, 2, 3, 1, 1), .5),
                rgb_sd=np.full((1, 2, 3, 1, 1), .25))


class Camera:
    """Keep decoded frames on temporary disk. Check PTS on the actual decoder output."""
    def __init__(self, view, directory, roots):
        self.view, self.directory, self.roots = view, directory, roots
        self.active = None

    def open(self, rel, length):
        raw = self.directory/f"{self.view}.rgb"
        status = self.directory/f"{self.view}.decode"
        self.active, self.pixels = None, None
        raw.unlink(missing_ok=True)
        path = next((r/rel for r in self.roots if (r/rel).is_file()), self.directory/rel)
        # Only the per-session cache for this camera is evictable. Never touch mounted inputs.
        if shutil.disk_usage(self.directory).free < 14 * 2**30:
            for old in (self.directory/"videos"/("observation.images."+VIEWS[self.view])).rglob("*.mp4"):
                if old != path:
                    old.unlink()
        local = not (ROOT/rel).exists() and not path.exists()
        status.write_text(json.dumps([rel, MEDIA[rel][0], int(length), local]))
        path = acquire(ROOT, rel, path)
        log = raw.with_suffix(".log")
        with log.open("w") as fp:
            subprocess.run(["ffmpeg","-y","-nostdin","-nostats","-xerror","-copyts","-threads","2",
                            "-i",str(path),"-map","0:v:0","-filter_threads","1","-vf",
                            "scale=128:96:flags=area,settb=1/90000,showinfo=checksum=0",
                            "-vsync","0","-pix_fmt","rgb24","-f","rawvideo",str(raw)],
                           stderr=fp, check=True)
        pts = []
        pattern = re.compile(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
        with log.open() as fp:
            for line in fp:
                m = pattern.search(line)
                if m:
                    assert int(m[1]) == len(pts)
                    pts.append(int(m[2]))
        self.pts = np.array(pts, dtype=float)/90000
        if not pts or not np.all(np.diff(self.pts) > 0) or raw.stat().st_size != len(pts)*np.prod(SIZE):
            raise ValueError(f"AV1 decode / timestamps {rel} {log}")
        self.pixels = np.memmap(raw, mode="r", dtype="uint8", shape=(len(pts), *SIZE))
        self.active = rel
        status.unlink()

    def fill(self, rows, i, j, out):
        starts = rows["starts"]
        errors = np.zeros(len(out), float)
        for k in range(i, j):
            spec = rows["sources"][k][self.view]
            if spec is None:
                continue
            rel, offset, start = spec
            if rel != self.active:
                self.open(rel, rows["lengths"][rel])
            lo, hi = starts[k:k+2]
            where = slice(lo-starts[i], hi-starts[i])
            src = slice(offset, offset+hi-lo)
            dt = self.pts[src] - start - rows["stamp"][lo:hi]
            if len(dt) != hi-lo or np.max(np.abs(dt)) >= LIMIT:
                raise ValueError(f"PTS mismatch in {rel} at episode {rows['ep'][k]}")
            errors[where] = dt
            out[where, self.view] = self.pixels[src]
        return errors


class Streams:
    def __init__(self, rows, directory):
        self.rows, self.directory = rows, directory
        roots = list({p.parent for p in Path("/kaggle/input").rglob("media_0?.json")
                      if p.parent.name == "real_media"})
        if not any((r/"media_01.json").is_file() for r in roots):
            raise FileNotFoundError("Add Input → geekdele/so101-phase09-real-media-01")
        for root in roots:
            for manifest in root.glob("media_0?.json"):
                for rel, entry in json.loads(manifest.read_text())["files"].items():
                    if tuple(entry) != MEDIA[rel] or not (root/rel).is_file():
                        raise ValueError(f"Incomplete attached cache {rel}")
        self.cameras = [Camera(v, directory, roots) for v in range(2)]

    def block(self, number):
        i, j = self.rows["spans"][number]
        n = self.rows["sizes"][i:j].sum()
        path = self.directory/f"batch{number%2}.npy"
        out = np.lib.format.open_memmap(path, mode="w+", dtype="uint8", shape=(n, 2, *SIZE))
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lambda cam: cam.fill(self.rows, i, j, out), self.cameras)
        if np.max(np.abs(a-b)) >= LIMIT:
            raise ValueError("Camera clock disagreement")
        out.flush()
        return path
