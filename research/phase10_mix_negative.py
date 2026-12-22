"""Train-only synthetic replacements. No evaluation masks or validation scores used."""
import csv
from collections import defaultdict
from hashlib import sha256
import numpy as np


def trials():
    for seed in (803,804,805):
        for mode in ("random","hard"):
            yield dict(seed=seed,ratio=25,dr=1,init="common",mode=mode,kind=f"negative_{mode}_s{seed}")


def read_absent(root,expected,wanted=None):
    import phase10_mix_data as mix
    file,=root.rglob("absent.csv")
    assert mix.hashfile(file)==expected
    records=defaultdict(list)
    seen=set()
    with file.open() as stream:
        for row in csv.DictReader(stream):
            assert (row["split"],row["dr"],row["present"],row["pixels"])==("train","1","0","0")
            key=row["uid"]
            assert key.endswith("-1-0") and key not in seen
            seen.add(key)
            if wanted is None or key in wanted:
                records[row["shard"]].append(row)
    assert len(seen)==2000
    out={}
    for name,rows in records.items():
        path=file.parent/"absent_bank"/(name+".npz")
        assert {r["sensor"] for r in rows}=={mix.hashfile(path)}
        with np.load(path,allow_pickle=False) as z:
            images=z["data"]
        for row in rows:
            rgb=images[int(row["offset"])]
            assert sha256(rgb).hexdigest()==row["rgb_hash"]
            out[row["uid"]]=mix.target(rgb,np.zeros((96,128),bool))
    assert out.keys()==(seen if wanted is None else wanted)
    return out


def select(sim_slots,all_negatives,scores,seed,mode):
    if len(sim_slots)!=1500 or len(set(sim_slots.values()))!=1500 or len(all_negatives)!=2000:
        raise ValueError("Expected distinct Train draws")
    if (scores.keys()!=all_negatives or not set(sim_slots.values())<=all_negatives
            or not all(0<=v<=1 for v in scores.values()) or mode not in ("random","hard")):
        raise ValueError("Invalid mining input")
    rng=np.random.default_rng(seed+10000)
    slots=list(map(int,rng.choice(sorted(sim_slots),150,replace=False)))
    kept={v for i,v in sim_slots.items() if i not in slots}
    pool=list(rng.permutation(sorted(all_negatives-kept)))
    if mode=="hard":
        pool.sort(key=scores.get,reverse=True)
    assert len(pool)==650
    return dict(zip(slots,map(str,pool[:150]),strict=True))


def replace(examples,draw,pairs,cfg,root):
    import phase10_mix_data as mix
    if cfg.get("cpu_check"):
        from pathlib import Path
        index=Path("/kaggle/working/negative_scores.csv")
    else:
        index,=root.rglob("negative_scores.csv")
    assert mix.hashfile(index)==cfg["scores"]
    with index.open() as f:
        scores={r["uid"]:float(r["confidence"]) for r in csv.DictReader(f)}
    choices=selection(draw,pairs,scores,cfg)
    items=read_absent(root,cfg["absent"],set(choices.values()))
    for i,k in choices.items():
        examples[i]=items[k]
    assert sum(not len(x[1]) for x in examples)==150


def selection(draw,pairs,scores,cfg):
    negatives={uid[:-1]+"0" for _,_,uid in pairs}
    slots={j:pairs[i][2][:-1]+"0" for j,(d,i) in enumerate(draw) if d}
    return select(slots,negatives,scores,cfg["seed"],cfg["mode"])
