"""Kaggle-only identical pixel and tile workloads. No GPU or model."""
import io
import tarfile
from time import monotonic, process_time

import numpy as np

from phase09_vault_codec import TILE, Reader, pack


def compare(pixels, tmp):
    """A 512-frame lossless round trip. Reads include page cache and library overhead."""
    data = np.asarray(pixels[:512])
    n = len(data)//TILE
    order = np.random.default_rng(43).permutation(n).tolist()
    shape = (TILE, *data.shape[1:])
    records = []
    for kind in ("npy", "tar", "hdf5", "zarr", "delta-zstd"):
        path = tmp/f"bench.{kind}"
        record = dict(format=kind, frames=len(data), input_bytes=data.nbytes)
        records.append(record)
        try:
            start = monotonic()
            cpu = process_time()
            if kind == "npy":
                np.save(path, data)
            elif kind == "tar":
                # A WebDataset-compatible sequence of key.npy members.
                with tarfile.open(path, "w") as stream:
                    for i in range(n):
                        buf = io.BytesIO()
                        np.save(buf, data[i*TILE:(i+1)*TILE])
                        member = tarfile.TarInfo(f"{i:06d}.npy")
                        member.size = buf.tell()
                        buf.seek(0)
                        stream.addfile(member, buf)
            elif kind == "zarr":
                import zarr
                a = zarr.open(str(path), mode="w", dtype="uint8", shape=data.shape, chunks=shape)
                a[:] = data
            elif kind == "hdf5":
                import h5py
                with h5py.File(path, "w") as h:
                    h.create_dataset("rgb", data=data, chunks=shape, compression="lzf")
            else:
                pack(path, data)
            record.update(write_s=monotonic()-start, write_cpu_s=process_time()-cpu,
                          bytes=sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                                if path.is_dir() else path.stat().st_size)

            def read(indexes):
                if kind == "tar":
                    with tarfile.open(path) as stream:
                        for i in indexes:
                            member = stream.extractfile(f"{i:06d}.npy")
                            yield np.load(io.BytesIO(member.read()), allow_pickle=False)
                elif kind == "delta-zstd":
                    yield from Reader(path).tiles(indexes)
                elif kind == "hdf5":
                    with h5py.File(path) as h:
                        for i in indexes:
                            yield h["rgb"][i*TILE:(i+1)*TILE]
                else:
                    array = np.load(path, mmap_mode="r") if kind == "npy" else zarr.open(str(path), mode="r")
                    for i in indexes:
                        yield array[i*TILE:(i+1)*TILE]

            for mode, indexes in (("sequential", list(range(n))), ("random_tiles", order)):
                start = monotonic()
                cpu = process_time()
                for i, arr in zip(indexes, read(indexes), strict=True):
                    if not np.array_equal(arr, data[i*TILE:(i+1)*TILE]):
                        raise ValueError(f"Pixel change {kind}")
                elapsed = monotonic()-start
                record[mode] = dict(seconds=elapsed, cpu_s=process_time()-cpu,
                                    frames_s=len(data)/elapsed)
            record["exact"] = True
        except (ImportError, TypeError, AttributeError) as exc:
            if kind not in ("hdf5", "zarr"):
                raise
            record["unsupported"] = str(exc)
    return records
