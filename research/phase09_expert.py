"""9u. Sidecar data only. No dependency on the planner or a simulator."""
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import numpy as np

VERSION="9u.1"
SPLITS=("train","validation","test","regression","diagnostic")
CHANNELS=("sensor","plans","truth","labels")
STATUS=("unseen","budget","rejected","feasible","chosen","executed")
TABLES={"task","subtask","query","candidate","segment","control","physics","recovery","replan",
        "camera","graph","observation","ik","edge","contact","evaluation","event","motion","node","alternative"}
INPUT=("q","v","ctrl_prev","pad","load","tcp","rotation","fsm","observed","gripper","remaining","history")
REWARD=("distance","alignment","stability","bilateral","rise","travel","placed_mm","collision",
        "force_excess","slip","distance_path","duration","recovery_cost","complete")


def clean(v):
    if isinstance(v,np.ndarray):
        return clean(v.tolist())
    if isinstance(v,np.generic):
        return clean(v.item())
    if isinstance(v,dict):
        return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):
        return [clean(x) for x in v]
    if isinstance(v,float) and not np.isfinite(v):
        return None
    return v


def wire(v):
    return json.dumps(clean(v),sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def filehash(path):
    with open(path,"rb") as f:
        return sha256_file(f)


def sha256_file(f):
    h=sha256()
    for chunk in iter(lambda:f.read(1<<20),b""):
        h.update(chunk)
    return h.hexdigest()


def verify(path):
    root=Path(path)
    m=json.loads((root/"manifest.json").read_bytes())
    if not m["complete"] or m["schema"]!=VERSION:
        raise ValueError("incomplete or incompatible")
    paths={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if paths!=(set(m["files"])|{"manifest.json"}):
        raise ValueError("different file set")
    for filename,meta in m["files"].items():
        f=root/filename
        if f.stat().st_size!=meta["bytes"] or filehash(f)!=meta["sha256"]:
            raise ValueError("damaged "+filename)
    return m


def unique_split(episodes,blocked=()):
    registry={}
    ids=set()
    for x in episodes:
        split=x["split"]
        if split not in SPLITS or x["id"] in ids:
            raise ValueError("bad split or duplicate episode")
        ids.add(x["id"])
        for key in ("seed","scene","placement","lineage","trajectory"):
            if key not in x:
                continue
            v=x[key]
            if key=="seed" and 3101000<=int(v)<=3101099:
                raise ValueError("reserved seed")
            if split=="train" and (v in blocked or x.get("oracle",False)):
                raise ValueError("held-out or oracle")
            if registry.setdefault((key,v),split)!=split:
                raise ValueError("leak "+key)


class Episode:
    """One atomic directory per episode, with independent observation, plan and label files."""
    def __init__(self,root,meta):
        self.meta=dict(meta,schema=VERSION,dataset="so101-tamp-v1",complete=False)
        unique_split([meta])
        key=self.meta["id"]
        if not re.fullmatch("[A-Za-z0-9_-]+",key):
            raise ValueError(key)
        self.dst=Path(root)/key
        if self.dst.exists():
            raise FileExistsError(self.dst)
        self.tmp=self.dst.with_name("."+key+"-"+str(os.getpid())+".partial")
        self.tmp.mkdir(parents=True)
        self.records={ch:[] for ch in CHANNELS}
        self.ids={key}
        self.files={}
        self.raw=0
        self.seen={}

    def event(self,kind,parent=None,channel="plans",**values):
        if kind not in TABLES or channel not in CHANNELS:
            raise ValueError(kind)
        parent=parent or self.meta["id"]
        if parent not in self.ids:
            raise KeyError(parent)
        key=f"{self.meta['id']}/{channel}/{len(self.records[channel])}"
        if kind=="candidate":
            if values.get("status") not in STATUS:
                raise ValueError("missing evaluation status")
            if values["status"]!="executed" and values.get("success") is not None:
                raise ValueError("unexecuted candidate cannot have a physical outcome")
        self.ids.add(key)
        self.records[channel].append(dict(id=key,parent=parent,kind=kind,data=clean(values)))
        return key

    def remember(self,p,raw):
        self.files[p.relative_to(self.tmp).as_posix()]=dict(bytes=p.stat().st_size,raw=raw,sha256=filehash(p))
        self.raw+=raw

    def arrays(self,channel,name,**data):
        if channel not in CHANNELS or not re.fullmatch("[A-Za-z0-9_-]+",name):
            raise ValueError(name)
        arrays={k:np.asarray(x) for k,x in data.items()}
        if any(x.dtype.hasobject for x in arrays.values()):
            raise ValueError("no object serialization")
        p=self.tmp/channel/(name+".npz")
        p.parent.mkdir(exist_ok=True)
        with p.open("xb") as f:
            np.savez_compressed(f,**arrays)
        self.remember(p,sum(x.nbytes for x in arrays.values()))
        return channel+"/"+p.name

    def finish(self,**counts):
        for ch,rows in self.records.items():
            if rows:
                p=self.tmp/(ch+".jsonl")
                with p.open("xb") as f:
                    for row in rows:
                        f.write(wire(row)+b"\n")
                self.remember(p,p.stat().st_size)
        m=dict(self.meta,**counts,files=self.files,raw=self.raw,complete=True)
        (self.tmp/"manifest.json").write_bytes(wire(m))
        verified=verify(self.tmp)
        self.tmp.rename(self.dst)
        return verified


def summary(m):
    sizes={}
    for k,v in m['files'].items():
        key=k.split('/')[0].split('.')[0]
        for a in ('rgb','depth','physics','seg','contact'):
            if '/'+a in k:
                key=a
        sizes[key]=sizes.get(key,0)+v["bytes"]
    return dict(id=m["id"],seed=m["seed"],scene=m["scene"],split=m["split"],size=sum(sizes.values()),
                raw=m["raw"],files=len(m["files"]),**{x+"_bytes":v for x,v in sizes.items()})
