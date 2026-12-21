"""Kaggle CPU. One verified overhead proxy per eligible episode for ratio screening."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from phase10_full_cache import catalog,tiles,sha,pinned
from phase10_full_protocol import paired_renderings,exposures


def pick(ep,eligible,seed):
    # Per-episode draw independent of worker, split size and physical shard order.
    return np.array([np.random.default_rng([seed,int(e)]).choice(np.flatnonzero(eligible&(ep==e)))
                     for e in np.unique(ep[eligible])],dtype=int)


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    t=catalog(cfg)
    origin=pinned("inventory.json",cfg["inventory"])
    blocks=json.loads(origin.read_text())["blocks"]
    pairs=paired_renderings(pinned("bank.csv",cfg["bank"]))
    assert len(pairs)==2000 and len(blocks)==len(t["jobs"])==289

    def sample(k):
        job=t["jobs"][k]
        b=blocks[k]
        path=origin.parent/"labels"/f"pseudo-{k:03d}.npz"
        assert b["block"]==k and sha(path)==b["digest"]
        with np.load(path,allow_pickle=False) as z:
            good=z["trainable"]
            ep=z["ep"]
            split=z["split"]
            assert b["eligible"]==[int((good&(split==s)).sum()) for s in range(2)]
            assert (split==t["group"][ep]).all() and (split<2).all()
            assert (z["view"][good]==0).all() and (z["reason"][good]==8).all()
            j=pick(ep,good,cfg["seed"])
            assert ((job[1]<=ep[j])&(ep[j]<job[2])).all()
            ix=z["index"][j]
            assert ((t["starts"][ep[j]]<=ix)&(ix<t["starts"][ep[j]+1])).all()
            loc=ix-t["starts"][job[1]]
            need=np.zeros(job[3],bool)
            need[loc]=True
            # Read just the requested Zstandard tiles from the mounted cache.
            rgb=np.zeros((len(j),96,128,3),np.uint8)
            for a,tile in tiles(job,need):
                take=np.flatnonzero((a<=loc)&(loc<a+len(tile)))
                rgb[take]=tile[loc[take]-a,0]
            bits=z["mask"][j]
            assert rgb.any((1,2,3)).all() and bits.any(1).all()
            return rgb,bits,np.column_stack([ep[j],ix,split[j],np.full(len(j),k),j])

    with ThreadPoolExecutor(4) as pool:
        rgb,bits,meta=[np.concatenate(part) for part in zip(*pool.map(sample,range(len(blocks))))]
    n=len(meta)
    train=meta[:,2]==0
    assert len(set(meta[:,0]))==n==len({sha256(x).digest() for x in rgb})
    assert [int(train.sum()),int((~train).sum())]==[2084,215]
    real=list(map(tuple,meta[train,3:]))
    trials={str(p):int((x[...,0]==0).sum()) for p,x in exposures(real,pairs,cfg["seed"])}
    out=Path("/kaggle/working/screen.npz")
    with out.open("xb") as f:
        np.savez_compressed(f,rgb=rgb,bits=bits,meta=meta)
    summary=dict(seed=cfg["seed"],train=len(real),validation=n-len(real),test=0,paired_scenes=len(pairs),
                 real_per_trial=trials,bytes=out.stat().st_size,archive=sha(out),config=cfg,optimizer_steps=0)
    out.with_suffix(".json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    main()
