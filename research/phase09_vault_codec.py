"""Reusable frame cache. Each file is a sequence of lossless, indexed uint8 tiles."""
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
import pyarrow as pa

from phase09_real_media import REVISION
from phase09_real_stream import COUNT, N, SIZE, VIEWS, apply_issues
from phase09_resume_state import position, sha

TILE = 64
STRIDE = int(np.prod(SIZE))*len(VIEWS)
HEADER = struct.Struct("<8sII")
MAGIC = b"SO101Z01"
FORMAT = "dual-rgb-u8-zstd-v1"


def encode(x):
    # All operations are modulo 256. The first frame of each tile is its own reference.
    data = np.empty_like(x)
    data[0] = x[0]
    np.subtract(x[1:], x[:-1], out=data[1:])
    data[..., 0] -= data[..., 1]
    data[..., 2] -= data[..., 1]
    return pa.Codec("zstd", compression_level=2).compress(memoryview(data).cast("B"))


def decode(encoded, count):
    data = pa.Codec("zstd").decompress(encoded, count*STRIDE)
    a = np.frombuffer(data, dtype=np.uint8).reshape(count, 2, *SIZE)
    if not a.flags.writeable:
        a = a.copy()
    a[..., 0] += a[..., 1]
    a[..., 2] += a[..., 1]
    for k in range(1, count):
        a[k] += a[k-1]
    return a


def pack(path, pixels):
    if pixels.dtype != np.uint8 or pixels.shape[1:] != (2, *SIZE):
        raise ValueError("Expect N × 2 × 96 × 128 × 3, uint8")
    n = len(pixels)
    count = (n+TILE-1)//TILE
    offsets = np.zeros(count+1, dtype="<u8")
    with path.open("wb") as f:
        f.write(HEADER.pack(MAGIC, n, TILE))
        f.write(offsets.tobytes())
        for k in range(count):
            offsets[k] = f.tell()
            f.write(encode(pixels[k*TILE:(k+1)*TILE]))
        offsets[-1] = f.tell()
        f.seek(HEADER.size)
        f.write(offsets.tobytes())


class Reader:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            magic, n, length = HEADER.unpack(f.read(HEADER.size))
            if magic != MAGIC or length != TILE or n <= 0:
                raise ValueError(f"Invalid cache header {path}")
            self.n = n
            count = (n+TILE-1)//TILE
            self.offsets = np.frombuffer(f.read(8*(count+1)), dtype="<u8")
            if (len(self.offsets) != count+1 or self.offsets[0] != f.tell() or
                    self.offsets[-1] != path.stat().st_size or
                    np.any(self.offsets[1:] <= self.offsets[:-1])):
                raise ValueError(f"Invalid tile offsets {path}")

    def tiles(self, order=None, packed=None):
        with (self.path.open("rb") if packed is None else io.BytesIO(packed)) as f:
            for k in range(len(self.offsets)-1) if order is None else order:
                lo, hi = map(int, self.offsets[k:k+2])
                f.seek(lo)
                yield decode(f.read(hi-lo), min(self.n-k*TILE, TILE))

    def unpack(self, target, packed=None):
        if self.n != len(target):
            raise ValueError("Block length mismatch")
        for k, part in enumerate(self.tiles(packed=packed)):
            target[k*TILE:k*TILE+len(part)] = part


def save_timeline(path, rows):
    # Exact stored values, no pickle, no task text or file path as a training feature.
    body = {k:rows[k] for k in ("q", "a", "tid", "stamp", "ep", "starts", "sizes", "views")}
    meta = {k:rows[k] for k in ("names", "vocab", "issues", "spans", "sources", "lengths")}
    body["meta"] = np.frombuffer(json.dumps(meta, default=lambda x:x.tolist()).encode(), dtype=np.uint8)
    np.savez(path, **body)


def load_timeline(path):
    with np.load(path, allow_pickle=False) as d:
        rows = json.loads(d["meta"].tobytes())
        rows.update({key: d[key] for key in d if key != "meta"})
    rows["vocab"] = {int(k):v for k,v in rows["vocab"].items()}
    if (rows["q"].shape != (N,6) or rows["a"].shape != (N,6)
            or not np.array_equal(rows["ep"], np.arange(COUNT))
            or len(rows["spans"]) != 289 or position(rows, 289)[:3] != (9793, N, COUNT)
            or not np.array_equal(np.diff(rows["starts"]), rows["sizes"])
            or rows["views"].shape != (COUNT, 2)):
        raise ValueError("Timeline mismatch")
    return rows


def combined(root, on_part=None):
    entries, paths, spans = {}, {}, {}
    parts = sorted(root.rglob("rgb-part-*.json"))
    for manifest in parts:
        part = json.loads(manifest.read_text())
        if part["revision"] != REVISION or part["format"] != FORMAT or not part["complete"]:
            raise ValueError(f"Uncommitted part {manifest}")
        lo, hi = part["start"], part["stop"]
        if (not 0 <= lo < hi <= 289 or manifest.name != f"rgb-part-{lo:03d}.json"
                or [b["index"] for b in part["blocks"]] != list(range(lo,hi))):
            raise ValueError(f"Overlapping, skipped or unordered blocks in {manifest}")
        files = dict(part["files"])
        expected = {f"rgb-{k:03d}.bin" for k in range(lo,hi)}
        if lo == 0:
            expected.add("timeline.npz")
        if set(files) != expected:
            raise ValueError(f"Files outside assigned interval {manifest}")
        files[manifest.name] = [manifest.stat().st_size, sha(manifest)]
        for name, entry in files.items():
            if name in entries or Path(name).name != name:
                raise ValueError(f"Duplicate or invalid filename {name}")
            entries[name] = entry
            paths[name] = manifest.parent/name
            if paths[name].stat().st_size != entry[0]:
                raise ValueError(f"Incomplete file {name}")
        for item in part["blocks"]:
            k = item["index"]
            if k in spans:
                raise ValueError("Duplicate block")
            spans[k] = item
        if on_part is not None:
            on_part(len(spans))
    if set(spans) != set(range(289)) or "timeline.npz" not in entries:
        raise ValueError("Cache incomplete, training disabled")
    if sha(paths["timeline.npz"]) != entries["timeline.npz"][1]:
        raise ValueError("Timeline hash mismatch")
    rows = load_timeline(paths["timeline.npz"])
    last = 0
    for k, (i,j) in enumerate(rows["spans"]):
        block = spans[k]
        if (i != last or not i < j <= COUNT or block["episodes"] != [i,j]
                or block["frames"] != rows["starts"][j]-rows["starts"][i]
                or f"rgb-{k:03d}.bin" not in paths):
            raise ValueError(f"Misaligned cache block {k}")
        last = j
        if k < 97 and block["issues"]:
            raise ValueError("Step 3316 RGB alignment changed")
        apply_issues(rows, block["issues"])
    return entries, paths


def raw_hash(arr):
    return hashlib.sha256(memoryview(arr).cast("B")).hexdigest()
