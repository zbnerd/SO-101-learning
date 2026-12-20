"""Read only causal policy inputs from a verified 9u packed episode.

A directory is opened once per episode. Each worker has a private file handle.
The caller supplies receipts from a second, read-only inventory, not the archive.
"""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from phase09_expert import filehash, VERSION


class ObservationReader:
    """Never resolve arbitrary input paths, outcome keys or action slices from a sample."""

    def __init__(self, directory, receipts, *, split, blocked=()):
        import pyarrow as pa
        root=Path(directory)
        if split not in ("train","validation","test"):
            raise ValueError("ineligible split")
        expected={}
        for r in receipts:
            if r["id"]!=root.name or r["name"] not in ("payload.zst","index.json"):
                continue
            if r["name"] in expected:
                raise ValueError("duplicate receipt")
            expected[r["name"]]=r
        if len(expected)!=2:
            raise ValueError("missing archive receipt")
        for name,r in expected.items():
            if (root/name).stat().st_size!=int(r["bytes"]) or filehash(root/name)!=r["sha256"]:
                raise ValueError("archive receipt mismatch")
        self._index=json.loads((root/"index.json").read_bytes())
        if (self._index["sha256"]!=expected["payload.zst"]["sha256"] or
                self._index["episode"]!=root.name):
            raise ValueError("wrong archive")
        self._pa=pa
        self._stream=(root/"payload.zst").open("rb")
        try:
            meta=json.loads(self._chunk(self._index["files"]["manifest.json"]["raw"]))
            if (not meta["complete"] or meta["schema"]!=VERSION or meta["id"]!=root.name or
                    meta["split"]!=split or meta.get("oracle") or 3101000<=int(meta["seed"])<=3101099
                    or any(meta.get(key) in blocked for key in ("seed","scene","lineage","placement","trajectory"))):
                raise ValueError("manifest not eligible")
            self.frames=int(meta["frames"])
            self._q=self._control("q")
            self._time=self._control("time")
            if (self._q.shape!=(self.frames,6) or self._time.shape!=(self.frames,) or not np.isfinite(self._q).all()
                or not np.isfinite(self._time).all() or not np.all(np.diff(self._time)>0)):
                raise ValueError("bad cadence or state")
        except BaseException:
            self._stream.close()
            raise

    def _chunk(self,key):
        start,n,length=self._index["blobs"][key]
        self._stream.seek(start)
        raw=bytes(self._pa.decompress(self._stream.read(n),length,codec="zstd"))
        if sha256(raw).hexdigest()!=key:
            raise ValueError("invalid slab")
        return raw

    def _control(self,k):
        dt,shape,keys=self._index["files"]["sensor/control.npz"]["arrays"][k]
        key,=keys
        return np.frombuffer(self._chunk(key),dt).reshape(shape)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self._stream.close()

    def observation(self,frame,history=1,cameras=("top","wrist_cam")):
        """Current and past states only. No padding, terminal input, seed or privileged metadata."""
        if (not isinstance(frame,int) or not isinstance(history,int) or history<1
                or not history-1<=frame<self.frames-1):
            raise IndexError("incomplete window or no action")
        if not set(cameras)<={"top","wrist_cam","front"}:
            raise ValueError("unknown camera")
        start=frame-history+1
        window=slice(start,frame+1)
        result=dict(q=self._q[window].copy(),time=self._time[window].copy())
        if cameras:
            rgb=self._index["files"]["sensor/rgb.npz"]["arrays"]
            for k in cameras:
                dt,shape,keys=rgb[k]
                if dt!="|u1" or shape!=[self.frames,96,128,3] or len(keys)!=self.frames:
                    raise ValueError("camera mismatch")
                result[k]=np.stack([np.frombuffer(self._chunk(key),np.uint8).reshape(shape[1:]) for key in keys[window]])
        return result
