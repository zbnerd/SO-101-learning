"""Sample the frozen two-camera cache on private CPU. Keep frame IDs and RGB on Kaggle."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import hashlib
import json
import struct
import time
import numpy as np
import pyarrow as pa

D=Path("/kaggle/input")
O=Path("/kaggle/working")


def pinned(name,digest):
    p,=D.rglob(name)
    with p.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    return p


def tile(f,offsets,start,n):
    a,b=map(int,offsets[start//64:start//64+2])
    f.seek(a)
    m=min(64,n-start)
    raw=pa.Codec("zstd").decompress(f.read(b-a),m*2*96*128*3)
    x=np.frombuffer(raw,np.uint8).copy().reshape(m,2,96,128,3)
    x[...,0]+=x[...,1]
    x[...,2]+=x[...,1]
    return x.cumsum(axis=0,dtype=np.uint8)


def positions(size):
    return sorted({int((size-1)*x) for x in (.08,.75)})


def sample(job,starts,split,valid,tid):
    folder,r,expected=job
    lo,hi=r["episodes"]
    n=r["frames"]
    base=starts[lo]
    assert n==starts[hi]-base
    valid=valid[lo:hi].copy()
    for e in r["issues"]:
        assert lo<=e["index"]<hi and e["index"]==e["episode"]
        valid[e["index"]-lo,("overhead","wrist").index(e["view"])]=False
    path=folder/f'rgb-{r["index"]:03d}.bin'
    assert path.stat().st_size==expected
    selected=[]
    with path.open("rb") as f:
        assert struct.unpack("<8sII",f.read(16))==(b"SO101Z01",n,64)
        count=(n+63)//64+1
        offsets=np.frombuffer(f.read(8*count),"<u8")
        assert offsets[0]==f.tell() and offsets[-1]==expected and np.all(offsets[1:]>offsets[:-1])
        last=-1
        for ep in range(lo,hi):
            if split[ep]=="test":
                continue
            for pos in positions(starts[ep+1]-starts[ep]):
                index=starts[ep]+pos
                local=index-base
                k=local//64*64
                if k!=last:
                    data=tile(f,offsets,k,n)
                    last=k
                for view in np.flatnonzero(valid[ep-lo]):
                    img=data[local-k,view]
                    selected.append((ep,pos,view,tid[index],img.copy()))
    return selected


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    files={name:pinned(name,h) for name,h in cfg["cache"].items()}
    groups=json.loads(pinned("episode_split.json",cfg["split"]).read_text())["episode_ids"]
    assert {k:len(x) for k,x in groups.items()}==dict(train=3493,validation=437,test=437)
    split={ep:k for k,v in groups.items() for ep in v}
    assert sorted(split)==list(range(4367))
    with np.load(files.pop("timeline.npz"),allow_pickle=False) as t:
        starts,valid,tid=t["starts"],t["views"],t["tid"]
        vocab=json.loads(t["meta"].tobytes())["vocab"]
        assert starts[-1]==len(tid)==2465943 and np.array_equal(t["ep"],np.arange(4367))
    train=Counter(vocab[str(tid[starts[i]])] for i in groups["train"])
    print("Train tasks",len(train),train.most_common(24),flush=True)
    (O/"tasks.json").write_text(json.dumps(vocab))
    jobs=[]
    for p in sorted(files.values(),key=lambda p:p.name):
        info=json.loads(p.read_text())
        assert info["complete"] and info["format"]=="dual-rgb-u8-zstd-v1"
        sizes=dict(info["files"])
        for r in info["blocks"]:
            jobs.append((p.parent,r,sizes[f'rgb-{r["index"]:03d}.bin'][0]))
    jobs.sort(key=lambda job:job[1]["index"])
    assert [r["index"] for _,r,_ in jobs]==list(range(289))
    boundaries=[r["episodes"] for _,r,_ in jobs]
    assert boundaries[0][0]==0 and boundaries[-1][1]==4367
    assert all(a[1]==b[0] for a,b in zip(boundaries,boundaries[1:]))
    stats={}
    t0=time.monotonic()
    parts={"train":[],"validation":[]}
    with ThreadPoolExecutor(6) as pool:
        for j,records in enumerate(pool.map(lambda job:sample(job,starts,split,valid,tid),jobs),1):
            for x in records:
                parts[split[x[0]]].append(x)
            if j%20==0 or j==289:
                print("Cache",j,"/289",round(time.monotonic()-t0,1),"s",flush=True)
    unique=set()
    for key,records in parts.items():
        before=len(records)
        kept=[]
        black=Counter()
        for r in records:
            if not r[-1].any():
                black[("overhead","wrist")[r[2]]]+=1
                continue
            digest=sha256(r[-1]).digest()
            if digest not in unique:
                kept.append(r)
                unique.add(digest)
        meta=np.array([r[:4] for r in kept],dtype=np.int64)
        if key=="train":
            from PIL import Image,ImageDraw
            rows=[r for r in kept if r[2]==0 and "plastic bin" in vocab[str(r[3])].lower()]
            plot=Image.new("RGB",(8*130,8*110))
            pen=ImageDraw.Draw(plot)
            for j,i in enumerate(np.linspace(0,len(rows)-1,64,dtype=int)):
                x,y=(j%8)*130,(j//8)*110
                plot.paste(Image.fromarray(rows[i][-1]),(x,y))
                pen.text((x+2,y+96),f"Train {j+1}",fill="white")
            plot.save(O/"train_chart.png")
        path=O/(key+"_rgb.npz")
        np.savez_compressed(path,meta=meta,rgb=np.stack([r[-1] for r in kept]))
        with path.open("rb") as f:
            stats[key]=dict(episodes=len(np.unique(meta[:,0])),images=len(kept),overhead=int((meta[:,2]==0).sum()),
                            wrist=int((meta[:,2]==1).sum()),black=dict(black),duplicate=before-len(kept)-sum(black.values()),
                            bytes=path.stat().st_size,
                            sha256=hashlib.file_digest(f,"sha256").hexdigest())
    summary=dict(stats=stats,split=cfg["split"],cache=cfg["cache"],test_images=0,train_tasks=len(train),
                 vocab=sha256((O/"tasks.json").read_bytes()).hexdigest(),seconds=time.monotonic()-t0)
    (O/"sample.json").write_text(json.dumps(summary,indent=2))
    print(stats,flush=True)


if __name__=="__main__":
    main()
