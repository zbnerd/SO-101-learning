"""9r development and held-out jaw ablation. No robot truth enters a policy."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch

import phase09_adapt as train
import phase09_adapt_roll as roll
from phase09_adapt import h, models, policy, scale
from phase09_adapt_matched_gate import DEVELOPMENT, NEW, freeze


K = "diffusion"
SOURCE = json.loads(Path("matched_source.json").read_text())


def write(name,item):
    (h.OUT/(name+".json")).write_text(json.dumps(item,indent=2,allow_nan=False))


def trial_fit(n,d,split,real,state,mode):
    label = f"{mode}_{n}"
    tic = perf_counter()
    net,meta = train.initialize(K,mode,state,train.SEED)
    losses = train.fit(K,mode,net,d,real,train.SEED)
    elapsed = perf_counter()-tic
    row = dict(kind=K,mode=mode,fit_s=elapsed,**meta,
               **train.metrics(net,K,d,d["val"][::16],d["stats"]))
    # Save fresh timings and weights exactly as measured. All v1 references are read-only.
    actual = train.save(net,K,split,d["stats"],row,h.OUT/(label+".pt"))
    result = dict(**row,label=label,size=n,split=split["split_sha256"],sha256=actual,
                  new_fit_s=elapsed,synthetic_rows=768,extra_real_rows=384 if mode=="mix" else 0)
    if n==5:
        past = SOURCE["pilot"][mode]
        assert list(row)==[k for k in past if k!="sha256"]
        metrics_match = all(row[k]==past[k] for k in row if k not in ("ms","fit_s"))
        # torch.save embeds the basename. Use a disposable v1-shaped envelope to compare.
        check = dict(row,fit_s=past["fit_s"],ms=past["ms"])
        with TemporaryDirectory(dir="/kaggle/temp") as temp:
            canonical = train.save(net,K,split,d["stats"],check,Path(temp)/(K+"_"+mode+".pt"))
        result.update(v1_sha256=past["sha256"],timing_normalized_sha256=canonical,
                      same_normalized=canonical==past["sha256"],same_metrics=metrics_match)
    print("training",label,result,flush=True)
    return result,[dict(r,size=n) for r in losses]


def fit():
    torch.set_num_threads(3)
    assert (train.SEED,train.UPDATES,train.BATCH)==(43,48,16)
    real = models.read("video","cpu")
    state = train.source(K)[0].state_dict()
    _,_,reference = train.read("diffusion_100")
    records,curves,split_info = [],[],{}
    for n in (5,17):
        d,split = scale.read(n,"cpu")
        assert split["train"]==reference["train"][:n] and split["validation"]==reference["validation"]
        assert not set(split["train"]+split["validation"])&set(DEVELOPMENT+NEW)
        assert all(reference["files"][k]==v for k,v in split["files"].items())
        if n==5:
            assert split["split_sha256"]==SOURCE["old_split"]
        rng = torch.Generator().manual_seed(train.SEED)
        idx = torch.randint(len(d["train"]),(train.UPDATES,train.BATCH),generator=rng)
        episodes = torch.where(d["left"][d["train"]]==0)[0]
        frequencies = torch.bincount(torch.searchsorted(episodes,idx.flatten()),minlength=n)
        assert len(episodes)==n and torch.all(frequencies>0)
        split_info[n] = dict(stream=sha256(idx.numpy().tobytes()).hexdigest(),seen=len(torch.unique(idx)),
                        sampled=frequencies.tolist(),**{k:v for k,v in split.items() if k!="files"})
        for mode in (("scratch","full","mix") if n==5 else ("scratch","full")):
            row,curve = trial_fit(n,d,split,real,state,mode)
            records.append(row)
            curves.extend(curve)
            h.write("matched_scores.csv",records)
            h.write("matched_curves.csv",curves)
        del d
    write("matched_training",dict(versions=dict(torch=str(torch.__version__),numpy=np.__version__),
          source=train.PRETRAIN[K],sim=split_info,batch=train.BATCH,updates=train.UPDATES,
          seed=train.SEED,models=records))


def document(name):
    return json.loads((h.OUT/("matched_"+name+".json")).read_text())


def table(name):
    with (h.OUT/("matched_"+name+".csv")).open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def run(i,devel):
    torch.set_num_threads(1)
    sleep(.6*i)
    first = DEVELOPMENT if devel else NEW
    arm = "dev" if devel else "new"
    lineup = ["full_5","mix_5","scratch_17","full_17"] if devel else document("freeze")["eligible"]
    variants = [] if devel else [("classical",None)]
    for row in document("training")["models"]:
        name = row["label"]
        if name in lineup:
            weights = roll.restore(K,h.OUT/(name+".pt"),row["sha256"],row["split"])
            variants.append((name,weights))
    assert set(lineup)=={k for k,w in variants if w}
    noise = torch.randn(900,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    rows,events,actions = [],[],[]
    with roll.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in first[i::3]:
                with patch.dict(roll.old.START,{"narrow":first[0]}):
                    scene = roll.old.layout("narrow",seed)
                for name,weights in variants:
                    task = roll.Task(args,seed,"E",{},camera)
                    if weights:
                        task.connect("jaw",K,weights,camera,noise)
                        task.tape = roll.Record(t,task)
                    row,ev = roll.measure(task,scene,"narrow",name)
                    row.update(scene=roll.fingerprint(scene),initial=task.tape.audit.digest,
                               learned=sum(r["applied"] for r in task.records),
                               delegated=int(bool(task.records)),partition=arm,**task.summary)
                    rows.append(row)
                    events.extend(ev)
                    actions.extend(dict(track=row["track"],**r) for r in task.records)
                h.write(f"matched_progress_{arm}{i}.csv",rows)
    return rows,events,actions


def dev(i):
    return run(i,True)


def test(i):
    return run(i,False)


def main():
    tic = perf_counter()
    fit()
    roll.parallel(dev,("matched_dev","matched_dev_events","matched_dev_steps"))
    gate = freeze(table("dev"),document("training")["models"],SOURCE["hashes"])
    write("matched_freeze",gate)
    print("eligible",gate,flush=True)
    roll.parallel(test,("matched_new","matched_new_events","matched_new_steps"))
    roll.pack()
    for f in ("replay.zip","full.zip"):
        (h.OUT/f).rename(h.OUT/("matched_"+f))
    write("matched_runtime",dict(total_s=perf_counter()-tic,dev=len(table("dev")),new=len(table("new"))))


if __name__=="__main__":
    main()
