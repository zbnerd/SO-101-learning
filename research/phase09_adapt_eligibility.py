"""Versioned GPU receipt checks before a separate development-only authority study."""
import hashlib
import json

from phase09_adapt_design import BATCH, SEEDS, SIZES, UPDATES, design, nominated
from phase09_adapt_selection import TRANSFER, WINNER


def scope(doc):
    if not (doc["winner"]==WINNER and doc["transfer"]==TRANSFER and
            doc["batch"]==BATCH and doc["updates"]==UPDATES):
        raise ValueError("different transfer design")
    train,val = [],None
    for n in SIZES:
        split = doc["splits"][str(n)]
        raw = {k:split[k] for k in ("train","validation","source")}
        expected = hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()
        if (expected!=split["split_sha256"] or len(set(split["train"]))!=n or
                len(split["train"])!=n or split["train"][:len(train)]!=train or
                set(split["train"])&set(split["validation"]) or
                len(set(split["validation"]))!=13 or len(split["validation"])!=13 or
                (val and split["validation"]!=val)):
            raise ValueError("non-nested or overlapping splits")
        train,val = split["train"],split["validation"]
    expected = set(design(WINNER,TRANSFER,TRANSFER))
    rows = doc["runs"]
    if {(r["size"],r["kind"],r["seed"],r["mode"]) for r in rows}!=expected or len(rows)!=len(expected):
        raise ValueError("incomplete or duplicate GPU runs")
    if doc["rollout"]!=nominated(rows,WINNER):
        raise ValueError("nomination differs from frozen rule")
    nominated_names = {r["name"] for r in doc["rollout"]}
    plan = []
    for r in rows:
        k,mode,n,s = (r[f] for f in ("kind","mode","size","seed"))
        split = doc["splits"][str(n)]
        if (r["name"]!=f"{k}_{mode}_{n}_{s}" or len(r["sha256"])!=64 or
                r["split"]!=split["split_sha256"] or r["seen"]!=split["train_frames"] or
                len(r["workers"])!=2 or {w["rank"] for w in r["workers"]}!={0,1} or
                not all(w["same"] and "T4" in w["device"] and w["peak_mib"]>0 and
                        w["rows"]==UPDATES*BATCH//2 for w in r["workers"])):
            raise ValueError("unverified training provenance")
        if s==SEEDS[0]:
            roles = ("jaw","close","lower_only","both") if r["name"] in nominated_names else ("jaw",)
            plan.extend((r,role) for role in roles)
    return plan
