"""9r replication with newly computed 5-demo checkpoints only. No use of v3 test data."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch

import phase09_adapt as train
import phase09_adapt_roll as roll
from phase09_adapt import h, models, policy, scale
from phase09_adapt_matched import K, SOURCE, write, document, table, trial_fit
from phase09_adapt_matched_replica import METHODS, screen
from phase09_adapt_matched_gate import DEVELOPMENT, NEW


def tensor_hash(items):
    hsh = sha256()
    for k,v in sorted(items.items()):
        hsh.update(repr((k,str(v.dtype),tuple(v.shape))).encode())
        hsh.update(v.detach().cpu().contiguous().numpy().tobytes())
    return hsh.hexdigest()


def diagnostic(row,d,split):
    # Preserve actual measurements. This throw-away archive isolates metadata differences.
    mode = row["mode"]
    file = h.OUT/(row["label"]+".pt")
    net = roll.restore(K,file,row["sha256"],row["split"])[K][0]
    v1 = SOURCE["pilot"][mode]
    fresh = torch.load(file,map_location="cpu",weights_only=True)["training"]
    normalized = {k:v1[k] if v!=v1[k] else v for k,v in fresh.items()}
    normalized["kind"] = K
    with TemporaryDirectory(dir="/kaggle/temp") as temp:
        comparison = train.save(net,K,split,d["stats"],normalized,Path(temp)/(K+"_"+mode+".pt"))
    row.update(all_metadata_normalized_sha256=comparison,
               same_payload_bytes=comparison==v1["sha256"],
               stats_digest=tensor_hash(d["stats"]),weights_digest=tensor_hash(net.state_dict()))
    row["label"] = "replica_"+row["label"]
    file.rename(h.OUT/(row["label"]+".pt"))


def fit():
    torch.set_num_threads(3)
    assert (train.SEED,train.UPDATES,train.BATCH)==(43,48,16)
    d,split = scale.read(5,"cpu")
    assert split["split_sha256"]==SOURCE["old_split"]
    real = models.read("video","cpu")
    assert len(real["train"])==23289 and len(real["val"])==2982
    state = train.source(K)[0].state_dict()
    _,_,ref = train.read("diffusion_100")
    assert split["train"]==ref["train"][:5] and split["validation"]==ref["validation"]
    assert all(ref["files"][k]==v for k,v in split["files"].items())
    records,curves = [],[]
    for mode in ("scratch","full","mix"):
        row,curve = trial_fit(5,d,split,real,state,mode)
        diagnostic(row,d,split)
        print("separate payload comparison",row["label"],row["same_payload_bytes"],flush=True)
        records.append(row)
        curves.extend(curve)
    h.write("matched_repeat_scores.csv",records)
    h.write("matched_repeat_curves.csv",curves)
    write("matched_repeat_training",dict(seed=train.SEED,torch=str(torch.__version__),numpy=np.__version__,
          source=train.PRETRAIN[K],old_split=split["split_sha256"],models=records,
          batch=train.BATCH,updates=train.UPDATES))


@torch.inference_mode()
def run(i,devel):
    torch.set_num_threads(1)
    sleep(.6*i)
    seeds = DEVELOPMENT if devel else NEW
    arm = "dev" if devel else "new"
    methods = METHODS if devel else document("repeat_freeze")["eligible"]
    weights = {r["label"]:roll.restore(K,h.OUT/(r["label"]+".pt"),r["sha256"],r["split"])
               for r in document("repeat_training")["models"] if r["label"] in methods}
    assert set(weights)==set(methods)
    noise = torch.randn(900,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    rows,events,actions = [],[],[]
    with roll.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in seeds[i::3]:
                with patch.dict(roll.old.START,{"narrow":seeds[0]}):
                    scene = roll.old.layout("narrow",seed)
                for name in methods:
                    task = roll.Task(args,seed,"E",{},camera)
                    task.connect("jaw",K,weights[name],camera,noise)
                    task.tape = roll.Record(t,task)
                    row,ev = roll.measure(task,scene,"narrow",name)
                    row.update(scene=roll.fingerprint(scene),initial=task.tape.audit.digest,
                               learned=sum(r["applied"] for r in task.records),
                               delegated=int(bool(task.records)),partition=arm,**task.summary)
                    rows.append(row)
                    events.extend(ev)
                    actions.extend(dict(track=row["track"],**r) for r in task.records)
                h.write(f"matched_repeat_progress_{arm}{i}.csv",rows)
    return rows,events,actions


def dev(i):
    return run(i,True)


def test(i):
    return run(i,False)


def main():
    start = perf_counter()
    fit()
    roll.parallel(dev,("matched_repeat_dev","matched_repeat_dev_events","matched_repeat_dev_steps"))
    gate = screen(table("repeat_dev"))
    write("matched_repeat_freeze",gate)
    print("eligible",gate,flush=True)
    if gate["eligible"]:
        roll.parallel(test,("matched_repeat_new","matched_repeat_new_events","matched_repeat_new_steps"))
    roll.pack()
    for f in ("replay.zip","full.zip"):
        (h.OUT/f).rename(h.OUT/("matched_repeat_"+f))
    write("matched_repeat_runtime",dict(total_s=perf_counter()-start,dev=len(table("repeat_dev")),
          new=len(table("repeat_new")) if gate["eligible"] else 0))


if __name__=="__main__":
    main()
