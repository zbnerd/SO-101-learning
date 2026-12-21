"""Private CPU job after a saved Full-Real run. Produce a blind, stratified Train audit.
Only aggregate counts may leave Kaggle. Manual decisions never default to absence.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from phase10_full_cache import catalog,sha,tiles,VIEWS
from phase10_full_teacher import REASONS,PSEUDO


def shortlist(records,n,seed):
    """Take at most one per episode per group. Retain random misses as well as conflicts."""
    rng=np.random.default_rng(seed)
    seen=set()
    result=[]
    for group in sorted(records):
        rows=records[group]
        episodes=set()
        for i in rng.permutation(len(rows)):
            row=rows[i]
            key=row["frame"],row["view"]
            if row["ep"] in episodes or key in seen:
                continue
            result.append(row)
            seen.add(key)
            episodes.add(row["ep"])
            if len(episodes)==n:
                break
    rng.shuffle(result)
    return result


def candidates(z,k,rng):
    ix=np.asarray(z["review"])
    train=z["split"]==0
    if not train[ix].all() or z["trainable"][ix].any():
        raise ValueError("Non-Train or accepted example in disagreement queue")
    for view in (0,1):
        valid=train&(z["view"]==view)
        for group,ids in (("disagreement",ix[(z["view"][ix]==view)&(z["reason"][ix]!=1)]),
                          ("missing",np.flatnonzero(valid&(z["reason"]==1))),
                          ("other_hold",np.flatnonzero(valid&~z["trainable"]&(z["reason"]!=1))),
                          ("accepted",np.flatnonzero(valid&z["trainable"]))):
            if len(ids)==0:
                continue
            shuffled=rng.permutation(ids)
            _,loc=np.unique(z["ep"][shuffled],return_index=True)
            for j in shuffled[loc]:
                if z["trainable"][j] and (view or z["reason"][j]!=PSEUDO):
                    raise ValueError("Unexpected positive")
                yield dict(block=k,frame=int(z["index"][j]),ep=int(z["ep"][j]),view=view,
                           proposal=int(j),group=group,reason=REASONS[z["reason"][j]],
                           confidence=float(z["quality"][j,0]),agreement=float(z["quality"][j,2]))


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    t=catalog(cfg)
    root,=[p.parent for p in Path("/kaggle/input").rglob("rpl_full_real/inventory.json")]
    p=json.loads((root/"progress.json").read_text())
    # A verified complete label inventory is independent of the student's training cursor.
    accepted_parent=("partial_progress" in cfg and sha(root/"progress.json")==cfg["partial_progress"]
                     and p["step"]==16200 and not p["completed"])
    if p["signature"]!=cfg["run"] or not (p["completed"] or accepted_parent):
        raise ValueError("Not the verified full run")
    inv=json.loads((root/"inventory.json").read_text())
    digests=[b["digest"] for b in inv["blocks"]]
    def digest(obj):
        return sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    if (inv["test"] or len(digests)!=289 or any(b["signature"]!=cfg["teacher_job"] for b in inv["blocks"])
            or digest([cfg["teacher_job"],digest(digests)])!=cfg["run"]):
        raise ValueError("Inconsistent labels")
    rng=np.random.default_rng(cfg["seed"])
    records={}
    for k,h in enumerate(digests):
        source=root/"labels"/f"pseudo-{k:03d}.npz"
        if sha(source)!=h:
            raise ValueError("Changed label block")
        with np.load(source,allow_pickle=False) as pack:
            z={field:pack[field] for field in pack.files if field not in ("mask","track")}
        for row in candidates(z,k,rng):
            records.setdefault((row["group"],row["view"]),[]).append(row)
    batch=shortlist(records,cfg["per_group"],cfg["seed"])
    output=Path("/kaggle/working/review")
    output.mkdir()
    import cv2
    written=set()
    for k,job in enumerate(t["jobs"]):
        rows=[(i,r) for i,r in enumerate(batch) if r["block"]==k]
        if not rows:
            continue
        base=int(t["starts"][job[1]])
        need=np.zeros(job[3],bool)
        for i,r in rows:
            ep=r["ep"]
            idx=r["frame"]
            if not (t["group"][ep]==0 and t["starts"][ep]<=idx<t["starts"][ep+1]
                    and 0<=idx-base<len(need) and t["views"][ep,r["view"]]):
                raise ValueError("Inconsistent split or episode")
            need[idx-base]=True
        for at,x in tiles(job,need):
            for i,r in rows:
                pos=r["frame"]-base-at
                if 0<=pos<len(x):
                    name=f"sample-{i:04d}.png"
                    if not cv2.imwrite(str(output/name),x[pos,r["view"],:,:,::-1]):
                        raise OSError(name)
                    r["file"]=name
                    written.add(i)
    if len(written)!=len(batch) or not batch:
        raise ValueError("Empty or incomplete blind review")
    forms=[dict(file=r["file"],status="unreviewed",occlusion="",class_name="",mask_file="",
                reviewer="",notes="") for r in batch]
    for name,rows in (("blind",forms),("key",batch)):
        with (output/(name+".csv")).open("x") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    counts={f"{g}_{VIEWS[v]}":sum((r["group"],r["view"])==(g,v) for r in batch) for g,v in records}
    (output/"counts.json").write_text(json.dumps(dict(selected=counts,reviewed=0,test=0)))


if __name__=="__main__":
    main()
