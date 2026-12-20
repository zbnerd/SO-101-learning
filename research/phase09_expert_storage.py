"""Lossless comparisons on the exact same data. No raw stream is discarded."""
import io
from pathlib import Path
import os
import json
import shutil
from hashlib import sha256
import numpy as np
import cv2
from phase09_expert import verify, summary, wire

LIMIT=12_000_000_000


def space(root,estimate=1_400_000_000):
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if used+estimate>LIMIT or shutil.disk_usage(root).free<estimate:
        raise OSError("Save this block, verify remote manifests and resume in a fresh output")


def bench(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest=verify(root)
    codec=pa.Codec('zstd',compression_level=3)
    stat=summary(manifest)
    raw=zip_size=dedup=images=zstd=rle=seg=png=rgb=refs=0
    blobs=set()
    for name,meta in manifest["files"].items():
        f=root/name
        raw+=meta["raw"]
        zip_size+=meta["bytes"]
        if not name.endswith(".npz"):
            dedup+=meta["bytes"]
            zstd+=len(codec.compress(f.read_bytes()))
            continue
        with np.load(f,allow_pickle=False) as inputs:
            if f.stem=="physics":
                stream=io.BytesIO()
                cols={}
                for key,a in inputs.items():
                    for j in range(a.shape[1] if a.ndim>1 else 1):
                        cols[key+str(j)]=a if a.ndim<2 else a[:,j]
                tbl=pa.table(cols)
                pq.write_table(tbl,stream,compression="zstd")
                stat["parquet_physics"]=stream.tell()
                stream.seek(0)
                assert pq.read_table(stream).equals(tbl)
            for k,a in inputs.items():
                for slab in (a if f.stem=="rgb" else (a,)):
                    payload=slab.tobytes()
                    comp=codec.compress(payload)
                    assert bytes(codec.decompress(comp,len(payload)))==payload
                    zstd+=len(comp)
                    sig=sha256(wire((str(slab.dtype),slab.shape))+payload).digest()
                    refs+=1
                    if sig not in blobs:
                        blobs.add(sig)
                        dedup+=len(comp)
                    if f.stem=="rgb":
                        rgb+=len(payload)
                        ok,b=cv2.imencode('.png',slab,[cv2.IMWRITE_PNG_COMPRESSION,2])
                        assert ok and np.array_equal(slab,cv2.imdecode(b,cv2.IMREAD_UNCHANGED))
                        png+=b.nbytes
                        images+=len(comp)
                    if f.stem.startswith("seg") and slab.ndim==2:
                        v=slab.ravel()
                        idx=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
                        runs=np.diff(idx).astype("<u4")
                        assert np.array_equal(np.repeat(v[idx[:-1]],runs),v)
                        rle+=len(codec.compress(runs.tobytes()+v[idx[:-1]].tobytes()))
                        seg+=len(comp)
    return dict(raw_A=raw,npz_B=zip_size,zstd=zstd,ref_C=dedup+refs*32,objects=len(blobs),references=refs,
                reconstruct_D=zstd-images,rgb_raw=rgb,rgb_png=png,rle_zstd=rle,seg_zstd=seg,**stat)
