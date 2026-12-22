"""Matched visual-domain screening. Only segmentation targets see the teacher masks."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
import torch
import phase10_rpl_bin as bin
from phase10_rpl_bin import collate,forward,score,hashfile,sample
from phase10_full_protocol import exposures,paired_renderings,RATIOS

ROOT=Path("/kaggle/input")
CFG={}
DOMAINS=("real_proxy","stock","randomized")


def trials():
    # With no simulated sample there is only one experiment, regardless of rendering.
    for parent in ("common","full"):
        for ratio in RATIOS:
            for dr in range(1 if ratio==100 else 2):
                yield dict(init=parent,ratio=ratio,dr=dr,kind=f"screen_{parent}_{ratio:03d}_{dr}")


def repeats():
    # Include the matched non-DR control and Full parent controls, with distinct output paths.
    for seed in (804,805):
        for r in trials():
            ratios=(25,50,75,90) if r["init"]=="common" else (25,50,75)
            if (r["dr"] and r["ratio"] in ratios) or r["kind"]=="screen_common_050_0":
                yield dict(r,seed=seed,kind=f'{r["kind"]}_s{seed}')


def configure(cfg):
    plan=repeats() if cfg.get("repeat") else trials()
    if "absent" in cfg:
        import phase10_mix_negative as negative
        plan=negative.trials()
    if not any(all(cfg[k]==v for k,v in spec.items()) for spec in plan):
        raise ValueError("Unknown ratio, rendering or parent")
    CFG.clear()
    CFG.update(cfg)


def model():
    net=bin.model()
    if CFG["init"]=="full":
        path,=ROOT.rglob("rpl_full_real/final.pt")
        if hashfile(path)!=CFG["full"]:
            raise ValueError("Unexpected Full parent")
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["step"]==74160 and state["epoch"]==1
        net.load_state_dict(state["net"],strict=True)
    return net


def target(rgb,mask):
    if mask.any():
        return sample(rgb,mask)
    # Only a controlled absence in simulation can produce an empty target.
    return torch.from_numpy(rgb),torch.empty(0,dtype=torch.long),torch.empty(0,4),torch.empty(0,96,128,dtype=torch.bool)


def load_bank(index,wanted):
    store=defaultdict(list)
    for row in csv.DictReader(index.open()):
        if row["uid"] in wanted:
            store[row["shard"]].append(row)
    samples={}
    for shard,rows in store.items():
        arrays=[]
        for key in ("sensor","teacher"):
            p=index.parent/"mix_bank"/f"{shard}-{key}.npz"
            assert {r[key] for r in rows}=={hashfile(p)}
            with np.load(p,allow_pickle=False) as z:
                arrays.append(z["data"])
        for r in rows:
            rgb,mask=[a[int(r["offset"])] for a in arrays]
            assert mask.any()==bool(int(r["present"])) and int(mask.sum())==int(r["pixels"])
            assert r["uid"] not in samples
            samples[r["uid"]]=target(rgb,mask)
    assert samples.keys()==wanted
    return samples


def data(expected):
    archive,=ROOT.rglob("screen.npz")
    index,=ROOT.rglob("bank.csv")
    if hashfile(archive)!=expected or hashfile(index)!=CFG["bank"]:
        raise ValueError("Screening inputs changed")
    with np.load(archive,allow_pickle=False) as z:
        rgb,meta=z["rgb"],z["meta"]
        masks=np.unpackbits(z["bits"],axis=1).reshape(-1,96,128).astype(bool)
    assert len(set(meta[:,0]))==len(rgb)==2299 and set(meta[:,2])=={0,1}
    train=np.flatnonzero(meta[:,2]==0)
    val=[sample(rgb[j],masks[j]) for j in np.flatnonzero(meta[:,2]==1)]
    assert len(val)==215
    pairs=paired_renderings(index)
    assert len(pairs)==2000
    draw=dict(exposures(list(map(tuple,meta[train,3:])),pairs,CFG["seed"]))[CFG["ratio"]].reshape(-1,2)
    synthetic={i:pairs[i][1+CFG["dr"]] for d,i in draw if d}
    # Keep positive and absent twins together. Hold all real examples until the end.
    rows=list(csv.DictReader(index.open()))
    validation=[]
    for dr in (0,1):
        pos=sorted(r["uid"] for r in rows if r["split"]=="validation" and r["present"]=="1" and int(r["dr"])==dr)
        assert len(pos)==240
        for a,b in zip(pos[::2],pos[1::2],strict=True):
            validation.extend((a,b,a[:-1]+"0",b[:-1]+"0"))
    assert len(set(validation))==960 and not set(validation).intersection(synthetic.values())
    sim=load_bank(index,set(validation)|set(synthetic.values()))
    real=[(rgb[j],masks[j]) for j in train]
    examples=[sim[synthetic[i]] if d else sample(*real[i]) for d,i in draw]
    if "absent" in CFG:
        import phase10_mix_negative as negative
        negative.replace(examples,draw,pairs,CFG,ROOT)
    return examples,[sim[k] for k in validation]+val


def report_by_rank(even,odd):
    if (len(even),len(odd))!=(588,587):
        raise ValueError("Expected 1175 validation cases")
    ordered=[None]*1175
    ordered[::2],ordered[1::2]=even,odd
    stats={}
    for key,rows in zip(DOMAINS,(ordered[960:],ordered[:480],ordered[480:960]),strict=True):
        assert sum(bool(cls) for cls,_ in rows)==(215 if key=="real_proxy" else 240)
        metric=bin.report(rows)["plastic_bin"]
        alarms=hits=0
        for classes,guesses in rows:
            accepted=[iou for _,p,iou in guesses if p>=.25]
            alarms+=int(not classes and bool(accepted))
            hits+=int(bool(classes) and bool(accepted) and accepted[0]>=.5)
        stats[key]=dict(metric,hits=hits,absent=len(rows)-metric["instances"],false_alerts=alarms)
    return stats
