"""9r-g. Bounded prefetch from the six read-only CPU cache mounts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np

from phase09_vault_codec import Reader, SIZE, raw_hash
from phase09_vault_metrics import cpu, delta
from phase09_pair_state import save_json


def read_packed(path, digest):
    start = monotonic()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"RGB checksum mismatch {path}")
    return data, monotonic()-start


def unpack(path, packed, info, dest, pool):
    from phase09_vault_codec import TILE, decode
    reader = Reader(path)
    if reader.n != info["frames"]:
        raise ValueError("RGB length mismatch")
    target = np.lib.format.open_memmap(dest, mode="w+", dtype="uint8", shape=(reader.n, 2, *SIZE))

    def tile(i):
        lo, hi = map(int, reader.offsets[i:i+2])
        start = i*TILE
        target[start:start+TILE] = decode(packed[lo:hi], min(reader.n-start, TILE))

    for _ in pool.map(tile, range(len(reader.offsets)-1)):
        pass
    if raw_hash(target) != info["rgb_sha256"]:
        raise ValueError(f"Restored RGB mismatch {path}")
    target.flush()


def producer(folder, blocks, first, stop):
    with ThreadPoolExecutor(1) as io, ThreadPoolExecutor(2) as pool:
        def read(k):
            path, _, digest = blocks[k]
            return io.submit(read_packed, path, digest)
        future = read(first)
        for k in range(first, len(blocks)):
            while k >= first+2 and not (folder/f"{k-2}.done").exists():
                if stop.wait(.05):
                    return
            if stop.is_set():
                return
            base = cpu()
            path, info, _ = blocks[k]
            save_json(folder/"cache.json", dict(block=k, task="압축 입력 대기"))
            packed, read_s = future.result()
            future = read(k+1) if k+1 < len(blocks) else None
            save_json(folder/"cache.json", dict(block=k, task="RGB 복원과 해시 확인"))
            t = monotonic()
            unpack(path, packed, info, folder/f"batch{k%2}.npy", pool)
            save_json(folder/f"{k}.supply", dict(**delta(base), read_hash_s=read_s,
                       uncompress_verify_s=monotonic()-t, bytes=len(packed)))
            del packed
            save_json(folder/f"{k}.ready", info["issues"])


@contextmanager
def supply(rank, blocks, cursor):
    import torch.distributed as dist
    from contextlib import ExitStack
    from threading import Event

    with ExitStack() as stack:
        name = [None]
        if rank == 0:
            name[0] = stack.enter_context(TemporaryDirectory(dir="/kaggle/temp"))
        dist.broadcast_object_list(name, src=0)
        folder = Path(name[0])
        if rank == 0:
            stop = Event()
            worker = stack.enter_context(ThreadPoolExecutor(1)).submit(producer, folder, blocks, cursor, stop)
            stack.callback(stop.set)

        def read(k):
            ready = folder/f"{k}.ready"
            tick = monotonic()
            while not ready.exists():
                if rank == 0 and worker.done():
                    worker.result()
                if monotonic()-tick > 480:
                    raise TimeoutError(f"Block {k} timeout. Save the latest completed checkpoint.")
                sleep(.05)
            return json.loads(ready.read_text()), np.load(folder/f"batch{k%2}.npy", mmap_mode="r")
        yield folder, read
