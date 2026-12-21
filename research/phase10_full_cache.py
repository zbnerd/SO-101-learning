"""Read-only access to the six 9r outputs. Episode and pixel IDs never leave Kaggle."""
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import pyarrow as pa
from phase10_rpl_real import pinned

SPLITS=("train","validation","test")
VIEWS=("overhead","wrist")
INVALID,BLACK,DUPLICATE,USABLE,HELD=range(5)


def catalog(cfg):
    files={k:pinned(k,v) for k,v in cfg["cache"].items()}
    ids=json.loads(pinned("episode_split.json",cfg["split"]).read_text())["episode_ids"]
    assert [len(ids[s]) for s in SPLITS]==[3493,437,437]
    assert sorted(ep for k in SPLITS for ep in ids[k])==list(range(4367))
    group=np.empty(4367,np.uint8)
    for i,k in enumerate(SPLITS):
        group[ids[k]]=i
    with np.load(files.pop("timeline.npz"),allow_pickle=False) as t:
        rows={key:t[key] for key in ("q","a","ep","starts","views","sizes","stamp","tid")}
        vocab=json.loads(t["meta"].tobytes())["vocab"]
    starts=rows["starts"]
    assert starts[0]==0 and starts[-1]==len(rows["tid"])==len(rows["stamp"])==2465943
    assert np.array_equal(rows["ep"],np.arange(4367)) and np.array_equal(np.diff(starts),rows["sizes"])
    assert all(rows[k].shape==(2465943,6) and np.isfinite(rows[k]).all() for k in ("q","a"))
    assert set(map(str,np.unique(rows["tid"])))<=vocab.keys()
    jobs=[]
    for m in sorted(files.values(),key=lambda p:p.name):
        meta=json.loads(m.read_text())
        assert meta["complete"] and meta["format"]=="dual-rgb-u8-zstd-v1"
        for b in meta["blocks"]:
            k=b["index"]
            a,z=b["episodes"]
            assert k==len(jobs) and a==(jobs[-1][2] if k else 0) and a<z
            assert starts[z]-starts[a]==b["frames"]
            for error in b["issues"]:
                ep=error["index"]
                assert a<=ep<z and error["episode"]==ep
                rows["views"][ep,VIEWS.index(error["view"])]=False
            path=m.parent/f"rgb-{k:03d}.bin"
            size,h=dict(meta["files"])[path.name]
            assert path.stat().st_size==size
            jobs.append((path,a,z,b["frames"],h))
    assert len(jobs)==289 and jobs[-1][2]==4367
    rows.update(group=group,jobs=jobs,vocab=vocab)
    return rows


def tiles(job,needed):
    path,a,z,n,h=job
    with path.open("rb") as f:
        assert struct.unpack("<8sII",f.read(16))==(b"SO101Z01",n,64)
        count=(n+63)//64+1
        offsets=np.frombuffer(f.read(count*8),"<u8")
        assert offsets[0]==f.tell() and offsets[-1]==path.stat().st_size
        assert np.all(offsets[1:]>offsets[:-1]) and len(needed)==n
        codec=pa.Codec("zstd")
        for j,i in enumerate(range(0,n,64)):
            end=min(i+64,n)
            if not needed[i:end].any():
                continue
            f.seek(int(offsets[j]))
            buf=codec.decompress(f.read(int(offsets[j+1]-offsets[j])),(end-i)*73728)
            x=np.frombuffer(buf,np.uint8).reshape(end-i,2,96,128,3)
            if not x.flags.writeable:
                x=x.copy()
            x[...,0]+=x[...,1]
            x[...,2]+=x[...,1]
            for r in range(1,len(x)):
                x[r]+=x[r-1]
            yield i,x


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def masks(rows,k):
    _,a,z,_,_=rows["jobs"][k]
    ep=np.repeat(np.arange(a,z),rows["sizes"][a:z])
    return ep,rows["group"][ep],rows["views"][ep].astype(bool)
