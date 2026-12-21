"""Matched Train-only exposure and paired evaluation. No execution permissions."""
from collections import Counter
import csv
from pathlib import Path
import numpy as np

RATIOS=(100,90,75,50,25,10,0)
GROUPS=("narrow","cube","bin","both")
SHAPES=("round_bin","square_bin")


def paired_renderings(path):
    """Index stable pairs by scene, excluding absent, hidden and duplicate RGB."""
    rows={}
    val=set()
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            if r["split"]=="validation":
                val.add(r["scene"])
                continue
            if r["split"]!="train" or int(r["present"])!=1:
                raise ValueError("Unexpected training domain")
            pair=rows.setdefault(r["scene"],{})
            dr=int(r["dr"])
            if dr in pair or dr not in (0,1):
                raise ValueError("Duplicate or invalid rendering")
            pair[dr]=r
    if val & rows.keys():
        raise ValueError("Scene leakage")
    used=set()
    eligible=[]
    for scene,pair in sorted(rows.items()):
        if len(pair)!=2 or any(not int(x["valid"]) for x in pair.values()):
            continue
        hashes={x["rgb_hash"] for x in pair.values()}
        if len(hashes)!=2 or hashes & used:
            continue
        used.update(hashes)
        eligible.append((scene,pair[0]["uid"],pair[1]["uid"]))
    return eligible


def exposures(real,synthetic,seed,steps=125,batch=16):
    """Real keys are (block, local proposal) from full_batches.index()[0][0].
    The caller switches initialization and nominal/randomized image, never the draw.
    Output columns are domain (0 real, 1 sim) and offset in the respective Train list.
    """
    n=steps*batch
    if n<=0 or batch<=0 or batch%2 or n%20 or min(len(real),len(synthetic))<n:
        raise ValueError("Insufficient distinct Train samples or inexact ratio budget")
    if len(set(real))!=len(real) or len({x[0] for x in synthetic})!=len(synthetic):
        raise ValueError("Duplicate Train instance")
    rng=np.random.default_rng(seed)
    r=rng.choice(len(real),n,replace=False)
    s=rng.choice(len(synthetic),n,replace=False)
    phases=rng.permutation(n)
    for pct in RATIOS:
        nr=n*pct//100
        domain=phases>=nr
        offsets=np.empty(n,dtype=np.int64)
        offsets[~domain]=r[:nr]
        offsets[domain]=s[:n-nr]
        yield pct,np.stack([domain,offsets],axis=1).reshape(steps,batch,2)


def paired_scores(rows,excluded_seeds,excluded_scenes,freeze):
    """Only accept complete records after safety gating. No exclusion of non-starters."""
    from phase10_rpl_generalize import pair,interval
    models=set("ABCDEFGH")
    if set(freeze)!=models or any(not freeze[k] for k in models):
        raise ValueError("Missing controller freeze")
    grid={k:{} for k in models}
    for r in rows:
        tag=r["controller"]
        seed=r["seed"]
        if (tag not in grid or r["frozen"]!=freeze[tag] or seed in grid[tag]
                or seed in excluded_seeds or r["scene"] in excluded_scenes
                or not r["scene"] or not r["initial_hash"]):
            raise ValueError("Scene overlap, unverified freeze or duplicate")
        if (any(type(r[k]) is not bool for k in ("complete","strict","executed"))
                or not r["executed"]>=r["complete"]>=r["strict"]):
            raise ValueError("Missing result or invalid physical outcome")
        grid[tag][seed]=r
    summary={}
    for tag in sorted(grid):
        data=grid[tag]
        identity={seed:tuple(r[k] for k in ("group","shape","scene","initial_hash"))
                  for seed,r in data.items()}
        if tag=="A":
            reference=identity
            if (len({v[2] for v in reference.values()})!=120
                    or Counter(v[:2] for v in reference.values())!=
                    Counter({(g,s):15 for g in GROUPS for s in SHAPES})):
                raise ValueError("Missing, duplicated or unbalanced independent cohort")
        if identity!=reference:
            raise ValueError("Unmatched initial conditions")
        for group in ("all",*GROUPS):
            seeds=[s for s,r in data.items() if group=="all" or r["group"]==group]
            for metric in ("complete","strict"):
                values={s:data[s][metric] for s in seeds}
                k=sum(values.values())
                summary[tag,group,metric]=dict(count=k,n=len(seeds),wilson95=interval(k,len(seeds)),
                    **{base:pair({s:grid[base][s][metric] for s in seeds},values) for base in "AB"})
    return summary
