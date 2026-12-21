"""Read-only archive audit, one small cache tile per mounted output. No MP4 or optimization."""
from pathlib import Path
import csv
import hashlib
import json
import struct
import numpy as np
import pyarrow as pa
import torch
from PIL import Image
from phase09_real_models import RealPolicy

D=Path("/kaggle/input")
O=Path("/kaggle/working")
config=json.loads(Path("rpl.json").read_text())


def pinned(name,digest):
    path,=D.rglob(name)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(name)
    return path


def weights(count):
    output=[]
    for k,details in config["exports"].items():
        def read(suffix,key):
            path=pinned(f"real4367_{k}_{suffix}.pt",details[key])
            return torch.load(path,map_location="cpu",weights_only=True)
        ck=read("resume","resume_sha256")
        saved=read("bin","export_sha256")
        assert ck["step"]==9793 and ck["epoch"]==saved["epoch"]==1
        net=RealPolicy(k,count)
        net.load_state_dict(ck["model"],strict=True)
        sd=net.legacy_state(saved["task_index"])
        assert sd.keys()==saved["state_dict"].keys() and all(torch.equal(t,saved["state_dict"][n]) for n,t in sd.items())
        output.append(dict(kind=k,parameters=sum(p.numel() for p in net.parameters()),tasks=count,
                           task_index=int(saved["task_index"]),exact=True,step=ck["step"],keys=sorted(ck),
                           heads={n:list(v.shape) for n,v in ck["model"].items()}))
    return output


def first_tile(path):
    with path.open("rb") as f:
        tag,n,stride=struct.unpack("<8sII",f.read(16))
        assert tag==b"SO101Z01" and stride==64 and n>=stride
        a,b=struct.unpack("<QQ",f.read(16))
        f.seek(a)
        raw=pa.Codec("zstd").decompress(f.read(b-a),stride*2*96*128*3)
    x=np.frombuffer(raw,np.uint8).copy().reshape(stride,2,96,128,3)
    x[...,0]+=x[...,1]
    x[...,2]+=x[...,1]
    return x.cumsum(axis=0,dtype=np.uint8)


def main():
    torch.set_num_threads(2)
    data={k:pinned(k,v) for k,v in config["cache"].items()}
    with np.load(data.pop("timeline.npz"),allow_pickle=False) as t:
        assert t["q"].shape==t["a"].shape==(2465943,6) and len(t["ep"])==4367
        n=len(json.loads(t["meta"].tobytes())["vocab"])
        valid=t["views"]
    cards=weights(n)
    indices=[]
    previews=[]
    for file in data.values():
        rec=json.loads(file.read_text())
        assert rec["complete"]
        indices.extend(r["index"] for r in rec["blocks"])
        r=next(r for r in rec["blocks"] if not r["issues"] and valid[r["episodes"][0]].all())
        path=file.with_name('rgb-%03d.bin'%r["index"])
        frames=first_tile(path)
        for index in (0,32,63):
            pair=np.concatenate(frames[index],axis=1)
            dest=O/"review"/f'{r["index"]}-{index}.png'
            dest.parent.mkdir(exist_ok=True)
            Image.fromarray(pair).save(dest)
            previews.append(dict(block=r["index"],offset=index,path=str(dest.relative_to(O)),reviewed=False))
    assert sorted(indices)==list(range(289))
    (O/"reuse.json").write_text(json.dumps(dict(cards=cards,blocks=len(indices),frames=2465943,
        episodes=4367,previews=previews,torch=str(torch.__version__),verified=True),indent=2))
    print("Verified",len(indices),len(previews),n,flush=True)


if __name__=="__main__":
    main()
