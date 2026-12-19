"""Second stage. Offline CPU-only RGB preparation from the immutable AV1 dataset."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import monotonic
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from phase09_real_media import MEDIA, REVISION, _check
from phase09_real_stream import Camera, Streams, SIZE, read_rows, tensors
from phase09_resume_feed import decode
from phase09_resume_state import sha
from phase09_vault import write
from phase09_vault_bench import compare
from phase09_vault_codec import FORMAT, Reader, pack, load_timeline, save_timeline, raw_hash

ROOT = Path(os.environ.get("SO101_AV1_ROOT", "/kaggle/input/datasets/geekdele/so101-bench-real-av1-4367"))
OUT = Path("/kaggle/working/rgb4367")


class MountedCamera(Camera):
    def open(self, rel, length):
        root, = self.roots
        path = _check(root/rel, rel)
        raw = self.directory/f"{self.view}.rgb"
        self.pixels = None
        with tqdm(total=length, unit="frame", desc=f"{self.view} · {path.name}",
                  position=self.view+1, mininterval=3, leave=False) as bar:
            def status(action, done, total, attempt):
                bar.set_description(f"{self.view} · {path.name} · {action} {attempt}", refresh=False)
                if done < bar.n:
                    bar.reset()
                bar.update(done-bar.n)
            self.pts = decode(path, raw, length, status)
        self.pixels = np.memmap(raw, mode="r", dtype=np.uint8, shape=(len(self.pts), *SIZE))
        self.active = rel


def build(start, stop):
    if not 0 <= start < stop <= 289:
        raise ValueError("Invalid split")
    # Nothing is fetched on a miss. This notebook has Internet disabled.
    if not all((ROOT/rel).is_file() and (ROOT/rel).stat().st_size == n for rel,(n,_) in MEDIA.items()):
        raise ValueError("Raw 290-file dataset is not completely mounted")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    manifest = OUT/f"rgb-part-{start:03d}.json"
    record = dict(format=FORMAT, revision=REVISION, start=start, stop=stop,
                  complete=False, files={}, blocks=[])

    def add(p):
        record["files"][p.name] = [p.stat().st_size, sha(p)]

    if start == 0:
        path = OUT/"timeline.npz"
        save_timeline(path, rows)
        copied = load_timeline(path)
        for key in ("q", "a", "tid", "ep", "starts", "stamp", "sizes", "views"):
            if not np.array_equal(rows[key], copied[key]):
                raise ValueError(f"Timeline mismatch {key}")
        for i, j in rows["spans"]:
            if not all(np.array_equal(x,y) for x,y in zip(tensors(rows,i,j), tensors(copied,i,j), strict=True)):
                raise ValueError("Rebuilt supervision differs from original")
        add(path)
        del copied
    with TemporaryDirectory(dir="/kaggle/temp") as name:
        tmp = Path(name)
        streams = Streams.__new__(Streams)
        streams.directory, streams.rows = tmp, rows
        streams.cameras = [MountedCamera(v, tmp, [ROOT]) for v in range(2)]
        for k in tqdm(range(start,stop), desc="Exact RGB blocks", mininterval=15):
            if (shutil.disk_usage(OUT).free < 1_200_000_000 or
                    sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) >= 18_000_000_000):
                print("Stopping at a verified block. Continue from", k, flush=True)
                record["stop"] = k
                break
            tick = monotonic()
            i,j = rows["spans"][k]
            issues = streams.block(k)
            if k < 97 and issues:
                raise ValueError("Previously exposed view no longer aligns")
            data = np.load(tmp/f"batch{k%2}.npy", mmap_mode="r")
            before = raw_hash(data)
            if not k:
                record["benchmark"] = compare(data,tmp)
                print("Formats", record["benchmark"], flush=True)
            elapsed = monotonic()-tick
            path = OUT/f"rgb-{k:03d}.bin"
            pack(path, data)
            verify = hashlib.sha256()
            for tile in Reader(path).tiles():
                verify.update(memoryview(tile).cast("B"))
            if verify.hexdigest() != before:
                raise ValueError("Cache verification failed")
            add(path)
            record["blocks"].append(dict(index=k, episodes=[i,j], frames=len(data),
                rgb_sha256=before, issues=issues, prepare_s=elapsed, total_s=monotonic()-tick))
            write(manifest, record)
            print("block", k, "frames", len(data), "MB", round(path.stat().st_size/1e6,1),
                  "ratio", round(path.stat().st_size/data.nbytes,3), "seconds",
                  round(monotonic()-tick,1), "free MB", shutil.disk_usage(OUT).free//10**6, flush=True)
            del data
    record["complete"] = bool(record["blocks"]) and len(record["blocks"]) == record["stop"]-start
    write(manifest, record)
    print("VERIFIED interval", start, record["stop"], "requested stop", stop, flush=True)
