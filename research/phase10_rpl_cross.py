"""Render paired held-out bin-present and bin-absent observations. No arm commands."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
import phase09_four as four
from phase09_gates_probe import rig,layout,cam,h,parallel

PLAN=json.loads(Path("allocation.json").read_text())


def worker(rank):
    torch.set_num_threads(1)
    rows=[]
    with rig() as (t,r,_,_):
        for row in PLAN["jobs"]["cross"][rank::3]:
            seed=row["seed"]
            scene=layout(row)
            objects=scene.props(cam.scene.prop)
            for present in (True,False):
                t.configure(seed,seed%5!=0)
                t.place(objects if present else [o for o in objects if o["name"]!=scene.shape])
                rgb,_,_,ids=four.sense(t.mj,t.m,t.d,t.opts,r,"top",True)
                mask=np.isin(ids,t.geoms["round_bin"])|np.isin(ids,t.geoms["square_bin"])
                assert rgb.shape==(192,256,3) and rgb.dtype==np.uint8
                if not present:
                    assert not mask.any()
                uid=f"{seed}-{int(present)}"
                path=h.OUT/(uid+".npz")
                np.savez_compressed(path,rgb=rgb,mask=mask)
                rows.append(dict(**row,shape=scene.shape,present=int(present),pixels=int(mask.sum()),uid=uid,
                                 sha256=sha256(path.read_bytes()).hexdigest(),mujoco=t.mj.__version__,commands=0))
    return (rows,)


if __name__=="__main__":
    parallel(worker,("cross",))
    rows=list(csv.DictReader((h.OUT/"cross.csv").open()))
    assert len(rows)==len({r["uid"] for r in rows})==240
    assert len({r["scene"] for r in rows})==120
    assert list(Counter((r["group"],r["shape"],r["present"]) for r in rows).values()).count(15)==16
    for row in rows:
        assert row["sha256"]==sha256((h.OUT/(row["uid"]+".npz")).read_bytes()).hexdigest()
    print("Sealed simulation test pairs",len(rows)//2)
