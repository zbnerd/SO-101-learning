"""Matched single-view and three-view sensor estimates, with post hoc scoring only."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import numpy as np
from phase10_rpl_depth import infer,h,policy


def measure(objs):
    def pick(names):
        group=[o for o in objs if o.class_name in names]
        if len(group)!=1:
            return None
        item,=group
        return item.class_name,item.position
    return pick(("block",)),pick(("round_bin","square_bin"))


def combine(observations):
    valid=[o for o in observations if o is not None]
    if len(valid)<2 or len(set(x[0] for x in valid))!=1:
        return None
    return valid[0][0],np.median([x[1] for x in valid],axis=0)


def main():
    index,=[p for p in Path("/kaggle/input").rglob("masks.csv")
            if sha256(p.read_bytes()).hexdigest()==json.loads(Path("mask_index.json").read_text())["index"]]
    model=policy.load()
    scenes=defaultdict(list)
    for row in csv.DictReader(index.open()):
        if row["split"]=="validation":
            scenes[row["scene"]].append(row)
    result=[]
    for uid,records in scenes.items():
        packets={}
        for item in records:
            def open_file(k):
                p=index.parent/"rpl_masks"/k/(item["uid"]+".npz")
                assert sha256(p.read_bytes()).hexdigest()==item[k]
                with np.load(p,allow_pickle=False) as z:
                    return dict(z)
            packets[float(item["offset"])]=measure(infer(open_file("sensor"),model)[0])
        assert set(packets)=={0.,-.085,.085}
        estimates={"central":packets[0.],"minus":packets[-.085],"plus":packets[.085],
                   "median":tuple(combine(col) for col in zip(*packets.values()))}
        target=open_file("teacher")["pose"][:,:3]
        for mode,objects in estimates.items():
            for j,answer in enumerate(objects):
                label=("block",item["shape"])[j]
                hit=bool(answer and answer[0]==label)
                residual=(answer[1]-target[j])*1000 if hit else None
                result.append(dict(scene=uid,group=item["group"],mode=mode,label=label,found=int(answer is not None),
                    predicted=answer[0] if answer else "",matched_class=int(hit),issued=0,
                    xy_mm=np.linalg.norm(residual[:2]) if hit else None,
                    z_to_origin_mm=residual[2] if hit else None))
    assert len(result)==384
    with (h.OUT/"fusion.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    (h.OUT/"fusion.json").write_text(json.dumps(dict(scenes=len(scenes),depth=policy.DEPTH_SHA,
                     index=sha256(index.read_bytes()).hexdigest(),issued=0)))


if __name__=="__main__":
    main()
