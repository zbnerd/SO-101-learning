"""Kaggle CPU. Verify before reading, convert without fitting or changing previous outputs."""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json
import numpy as np
import pyarrow as pa
import subprocess
import shutil
import phase09_hover as h
from phase09_expert import filehash,wire
from phase09_expert_pack import pack,video
from phase09_expert_convert import catalog,views,parquet,rank_sets

if __name__=="__main__":
    src=[p for p in Path("/kaggle/input").rglob("expert") if p.is_dir() and
         any(k in p.parts for k in ("so101-gates-chain","so101-gates-ledger"))]
    data=catalog(src)
    assert len(data)==20 and sum(m["split"]=="regression" for p,m in data.values())==10
    index=episode=0
    receipts=[]
    for name,(p,m) in sorted(data.items()):
        dst=h.OUT/"blocks"/name
        start=perf_counter()
        size=pack(p,dst)
        dt=perf_counter()-start
        rgb=video(p)
        delta=perf_counter()-start-dt
        counts=Counter()
        frames=0
        if m["split"]!="regression":
            out=dst/"views.jsonl"
            with out.open("xb") as f:
                for tag,v in views(p,m):
                    counts[tag]+=1
                    f.write(wire([tag,v])+b"\n")
            frames=parquet(p,dst/"frames.parquet",episode,index)
            assert frames==counts["G"]
            index+=frames
            episode+=1
        else:
            counts.update(tag for tag,row in rank_sets(p))
        receipt=dict(id=name,split=m["split"],hash=filehash(p/"manifest.json"),frames=frames,pack_C=size,
            source_B=sum(f.stat().st_size for f in p.rglob("*") if f.is_file()),rgb_ffv1=rgb,
            pack_verify_s=dt,ffv1_s=delta,**{k:counts[k] for k in "ABCDEFGH"})
        receipt.update({f.name:filehash(f) for f in dst.iterdir()})
        receipts.append(receipt)
        print("DONE",name,flush=True)
    h.write("compression.csv",receipts)
    (h.OUT/"runtime.json").write_bytes(wire(dict(sources=len(src),episodes=len(data),frames=index,pyarrow=pa.__version__,
             numpy=np.__version__,video=bool(shutil.which("ffmpeg")))))
