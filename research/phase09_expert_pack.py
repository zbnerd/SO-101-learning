"""Self-contained immutable blocks. Byte lossless. Indexed by observation rather than search node."""
from hashlib import sha256
from pathlib import Path
import json
import shutil
import subprocess
import numpy as np
from phase09_expert import filehash,wire

LIMIT=12_000_000_000


def pack(root,dst,limit=LIMIT):
    import pyarrow as pa
    codec=pa.Codec("zstd",compression_level=3)
    root,dst=Path(root),Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    temp=dst.with_name("."+dst.name+".partial")
    temp.mkdir(parents=True)
    index={"episode":root.name,"files":{},"blobs":{}}
    payload=temp/"payload.zst"
    with payload.open("xb") as writer:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel=path.relative_to(root).as_posix()
            def store(block):
                key=sha256(block).hexdigest()
                if key not in index["blobs"]:
                    data=codec.compress(block)
                    if writer.tell()+len(data)>limit:
                        raise OSError("block limit")
                    index["blobs"][key]=[writer.tell(),len(data),len(block)]
                    writer.write(data)
                return key
            if path.suffix!=".npz":
                index["files"][rel]={"raw":store(path.read_bytes())}
                continue
            with np.load(path,allow_pickle=False) as archive:
                arrays={}
                for k,a in archive.items():
                    slabs=a if rel=="sensor/rgb.npz" else (a,)
                    arrays[k]=[a.dtype.str,a.shape,[store(v.tobytes()) for v in slabs]]
                index["files"][rel]={"arrays":arrays}
    index["sha256"]=filehash(payload)
    (temp/"index.json").write_bytes(wire(index))
    size=sum(f.stat().st_size for f in temp.iterdir())
    if size>limit:
        raise OSError("index exceeds block")
    validate(temp,root)
    temp.rename(dst)
    return size


def unpack(base):
    obj=json.loads((base/"index.json").read_text())
    data=base/"payload.zst"
    import pyarrow as pa
    if obj["sha256"]!=filehash(data):
        raise ValueError("payload hash")
    with data.open("rb") as stream:
        def read(key):
            start,n,length=obj["blobs"][key]
            stream.seek(start)
            raw=bytes(pa.decompress(stream.read(n),length,codec="zstd"))
            if sha256(raw).hexdigest()!=key:
                raise ValueError("slab hash")
            return raw
        for name,fields in obj["files"].items():
            if "raw" in fields:
                yield name,read(fields["raw"])
            else:
                arrays={}
                for k,(dt,shape,keys) in fields["arrays"].items():
                    v=b"".join(read(key) for key in keys)
                    arrays[k]=np.frombuffer(v,dt).reshape(shape)
                yield name,arrays


def validate(base,root):
    seen=set()
    for name,data in unpack(base):
        seen.add(name)
        if isinstance(data,bytes):
            assert data==(root/name).read_bytes()
        else:
            with np.load(root/name,allow_pickle=False) as z:
                assert set(data)==set(z.files)
                for k,a in z.items():
                    b=data[k]
                    assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    assert seen=={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def video(root):
    """Count lossless FFV1 bytes only after a byte-exact RGB round trip."""
    binary=shutil.which("ffmpeg")
    if not binary:
        return None
    cmd=[binary,"-v","error","-threads","1"]
    size=0
    with np.load(root/"sensor/rgb.npz") as data:
        for a in data.values():
            raw=a.tobytes()
            mp=subprocess.run(cmd+["-f","rawvideo","-pix_fmt","rgb24","-s","128x96","-r","30","-i","pipe:",
                "-c:v","ffv1","-pix_fmt","bgr0","-threads","1","-f","matroska","pipe:"],
                input=raw,stdout=subprocess.PIPE,check=True,timeout=90).stdout
            decoded=subprocess.run(cmd+["-i","pipe:","-pix_fmt","rgb24","-f","rawvideo","pipe:"],
                input=mp,stdout=subprocess.PIPE,check=True,timeout=90).stdout
            if decoded!=raw:
                raise ValueError("RGB mismatch")
            size+=len(mp)
    return size
