"""Nested transfer study constants and paired sample schedules. No learning in this module."""
import numpy as np

SIZES = (5, 10, 17, 30, 50, 100)
SEEDS = (43, 47, 53)
UPDATES = 800
BATCH = 128


def schedule(n, seed, updates=UPDATES, batch=BATCH):
    """Shuffle without replacement in epochs, and consume the same stream on both arms."""
    if n < 1 or updates < 1 or batch < 1:
        raise ValueError("empty training schedule")
    rng = np.random.default_rng(seed)
    rows = updates*batch
    return np.concatenate([rng.permutation(n) for _ in range((rows+n-1)//n)])[:rows].reshape(updates,batch)


def design(winner, transfer, kinds):
    for n in SIZES:
        for k in kinds:
            if k!=winner and n!=17:
                continue
            for seed in (SEEDS if k==winner else SEEDS[:1]):
                for mode in ("scratch",transfer[k]):
                    yield n,k,seed,mode


def gpu_check_pair():
    """Extra Diffusion replicate, outside the 40-condition grid."""
    return [(17, "diffusion", 47, mode) for mode in ("scratch", "full")]


def nominated(runs, winner):
    """Pick the primary seed only; never select a seed by its measured performance."""
    choices = []
    for scratch in (True,False):
        pool = [r for r in runs if r["kind"]==winner and (r["mode"]=="scratch")==scratch
                and r["seed"]==SEEDS[0]]
        choices.append(min(pool,key=lambda r:(-r["close_f1"],r["false_close"],r["jaw_deg"],r["size"])))
    return choices


def covered(ends, seed, rows):
    """At least one observation from each source episode, then uniform frame draws."""
    ends = np.asarray(ends,dtype=int)
    starts = np.r_[0,ends[:-1]+1]
    if rows < len(ends) or not len(ends) or (ends<starts).any():
        raise ValueError("insufficient coverage")
    rng = np.random.default_rng(seed)
    chosen = rng.integers(starts,ends+1)
    remainder = rng.integers(0,ends[-1]+1,size=rows-len(ends))
    return rng.permutation(np.r_[chosen,remainder])


def screen(rows):
    """The scale-up isolates transfer from auxiliary data and head-only optimization."""
    selected = {}
    for r in rows:
        if r["mode"] not in ("vision","state","full"):
            continue
        key = (-float(r["close_f1"]),float(r["false_close"]),float(r["jaw_deg"]),r["mode"])
        if r["kind"] not in selected or key < selected[r["kind"]]:
            selected[r["kind"]] = key
    if len(selected)!=3:
        raise ValueError("incomplete family sweep")
    return min(selected,key=selected.get),{k:v[-1] for k,v in selected.items()}
