"""Paired stock and randomized stationary training renders. No commands or physical rollout."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from collections import Counter
import cv2
import numpy as np
import torch
import phase09_four as four
from phase09_gates_probe import rig,layout,cam,h,parallel

PLAN=json.loads(Path("allocation.json").read_text())
TARGET=Path("/kaggle/working/mix_bank")


def render(t,r,row,dr,present,base):
    seed=row["seed"]
    scene=layout(row)
    m=t.m
    m.cam_fovy[t.top],m.light_dir[:],m.mat_rgba[:]=base
    rng=np.random.default_rng(seed+301)
    t.configure(seed,dr)
    objects=scene.props(cam.scene.prop)
    sigma=0.
    alpha=1.
    if dr:
        for obj in objects:
            obj.update(material=rng.choice(["cloth","gloss"]),color=int(rng.integers(7)),
                       scale=float(rng.uniform(.90,1.03)))
        objects[0]["angle"]=float(rng.uniform(-np.pi,np.pi))
        m.cam_fovy[t.top]*=float(rng.uniform(.91,1.09))
        rays=base[1]+rng.normal(0,.11,base[1].shape)
        m.light_dir[:]=rays/np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1.e-6)
        sigma=float(rng.uniform(1.,5.))
        alpha=float(rng.uniform(.28,.72))
    distractor=False
    if seed%3==1:
        for p in np.random.default_rng(seed+1001).uniform([.05,-.18],[.28,.18],(32,2)):
            if np.linalg.norm(p-scene.cube[:2])>.065 and np.linalg.norm(p-scene.dest[:2])>.18:
                objects.append(cam.scene.prop("can",p,3))
                distractor=True
                break
    t.place([o for o in objects if present or o["name"]!=scene.shape])
    if present and dr:
        mats=np.unique(m.geom_matid[t.geoms[scene.shape]])
        assert np.all(mats>=0)
        m.mat_rgba[mats,3]=alpha
    t.mj.mj_forward(m,t.d)
    rgb,_,_,ids=four.sense(t.mj,m,t.d,t.opts,r,"top",True)
    rgb=cv2.resize(rgb,(128,96),interpolation=cv2.INTER_AREA)
    if dr:
        rgb=np.clip(cv2.GaussianBlur(rgb,(3,3),.75)+rng.normal(0,sigma,rgb.shape),0,255).astype(np.uint8)
    dest=np.isin(ids,t.geoms["square_bin"])|np.isin(ids,t.geoms["round_bin"])
    mask=cv2.resize(dest.astype(np.uint8),(128,96),interpolation=cv2.INTER_NEAREST).astype(bool)
    assert present or not mask.any()
    rec=dict(**row,uid=f"{seed}-{int(dr)}-{int(present)}",dr=int(dr),present=int(present),shape=scene.shape,
             valid=int(not present or mask.any()),pixels=int(mask.sum()),distractor=int(distractor),
             brightness=float(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).mean()),fovy=float(m.cam_fovy[t.top]),
             noise_sigma=sigma,alpha=alpha,rgb_hash=sha256(rgb).hexdigest(),commands=0)
    return rgb,mask,rec


def worker(rank):
    torch.set_num_threads(1)
    TARGET.mkdir(exist_ok=True,parents=True)
    rows=[]
    with rig() as (t,r,_,_):
        base=t.m.cam_fovy[t.top],t.m.light_dir.copy(),t.m.mat_rgba.copy()
        todo=PLAN["jobs"]["mix-bank"][rank::3]
        for start in range(0,len(todo),32):
            records=[]
            for row in todo[start:start+32]:
                for dr in (False,True):
                    for present in ((True,False) if row["split"]=="validation" else (True,)):
                        records.append(render(t,r,row,dr,present,base))
            shard=f"bank-{rank}-{start//32:03d}"
            hashes=[]
            for name,i in (("sensor",0),("teacher",1)):
                path=TARGET/f"{shard}-{name}.npz"
                with path.open("xb") as f:
                    np.savez_compressed(f,data=np.stack([x[i] for x in records]))
                hashes.append(sha256(path.read_bytes()).hexdigest())
            for j,(_,_,rec) in enumerate(records):
                rows.append(dict(**rec,shard=shard,offset=j,sensor=hashes[0],teacher=hashes[1]))
            print("BANK",rank,min(len(todo),start+32),"/",len(todo),flush=True)
    return (rows,)


if __name__=="__main__":
    parallel(worker,("bank",))
    rows=list(csv.DictReader((h.OUT/"bank.csv").open()))
    assert len(rows)==len({x["uid"] for x in rows})==4960
    for key in ("scene","seed","rgb_hash"):
        groups=[{x[key] for x in rows if x["split"]==s} for s in ("train","validation")]
        assert not groups[0]&groups[1]
    summary=[]
    for name in ("train","validation"):
        for dr in ("0","1"):
            sub=[r for r in rows if (r["split"],r["dr"])==(name,dr)]
            pos=[r for r in sub if r["present"]=="1"]
            parts=Counter((r["group"],r["shape"]) for r in pos)
            assert len(parts)==8 and set(parts.values())==({250} if name=="train" else {30})
            summary.append(dict(split=name,dr=int(dr),positive=len(pos),negative=len(sub)-len(pos),
                         eligible=sum(int(x["valid"]) for x in pos),
                         rgb_unique=len(set(x["rgb_hash"] for x in pos)),
                         brightness_median=float(np.median([float(x["brightness"]) for x in pos]))))
    meta=dict(summary=summary,images=len(rows),scenes=len(set(x["scene"] for x in rows)),commands=0,
              bytes=sum(p.stat().st_size for p in TARGET.glob("*.npz")),
              manifest=sha256((h.OUT/"bank.csv").read_bytes()).hexdigest())
    (h.OUT/"bank_info.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
