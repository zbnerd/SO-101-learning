"""Two additional initialization seeds. Development scenes only, no Test routines."""
from hashlib import sha256
import json
from time import perf_counter,sleep
from unittest.mock import patch

import torch
import numpy as np

from phase09_adapt import h,models,scale,source,initialize,fit,read,save,metrics,UPDATES,BATCH
import phase09_adapt_roll as roll


SEEDS = (47,53)
DEVELOPMENT = tuple(range(3301000,3301006))
KIND = "diffusion"


def train():
    torch.set_num_threads(3)
    assert (UPDATES,BATCH)==(48,16)
    state,_,receipt = source(KIND)
    init = state.state_dict()
    real = models.read("video","cpu")
    _,_,ref = read("diffusion_100")
    assert len(real["train"])==23289
    scores,curves = [],[]
    for n in (5,17):
        d,split = scale.read(n,"cpu")
        assert split["train"]==ref["train"][:n] and split["validation"]==ref["validation"]
        assert all(ref["files"][k]==v for k,v in split["files"].items())
        for s in SEEDS:
            stream = torch.randint(len(d["train"]),(UPDATES,BATCH),generator=torch.Generator().manual_seed(s))
            ends = torch.where(d["left"][d["train"]]==0)[0]
            assert len(torch.unique(torch.searchsorted(ends,stream.flatten())))==n
            for mode in (("scratch","full","mix") if n==5 else ("scratch","full")):
                start = perf_counter()
                model,meta = initialize(KIND,mode,init,s)
                losses = fit(KIND,mode,model,d,real,s)
                elapsed = perf_counter()-start
                label = f"{mode}_{n}_{s}"
                row = dict(kind=KIND,mode=mode,size=n,seed=s,label=label,
                        stream=sha256(stream.numpy().tobytes()).hexdigest(),seen=len(torch.unique(stream)),
                        fit_s=elapsed,synthetic_rows=BATCH*UPDATES,extra_real_rows=384 if mode=="mix" else 0,
                        source=receipt["sha256"],split=split["split_sha256"],**meta,
                        **metrics(model,KIND,d,d["val"][::16],d["stats"]))
                row["sha256"] = save(model,KIND,split,d["stats"],row,h.OUT/(label+".pt"))
                scores.append(row)
                curves.extend(dict(r,label=label,seed=s,size=n) for r in losses)
                h.write("matched_seeds_scores.csv",scores)
                h.write("matched_seeds_curves.csv",curves)
                (h.OUT/"matched_seeds_training.json").write_text(json.dumps(scores,allow_nan=False,indent=2))
                print("fit",label,round(elapsed,2),row["rmse_deg"],flush=True)
        del d


@torch.inference_mode()
def run(i):
    torch.set_num_threads(1)
    sleep(.6*i)
    scores = json.loads((h.OUT/"matched_seeds_training.json").read_text())
    weights = {r["label"]:roll.restore(KIND,h.OUT/(r["label"]+".pt"),r["sha256"],r["split"])
               for r in scores}
    assert len(weights)==10
    noise = torch.randn(900,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    rows,events,actions = [],[],[]
    with roll.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in DEVELOPMENT[i::3]:
                with patch.dict(roll.old.START,{"narrow":DEVELOPMENT[0]}):
                    scene = roll.old.layout("narrow",seed)
                for name,model in weights.items():
                    task = roll.Task(args,seed,"E",{},camera)
                    task.connect("jaw",KIND,model,camera,noise)
                    task.tape = roll.Record(t,task)
                    row,ev = roll.measure(task,scene,"narrow",name)
                    row.update(scene=roll.fingerprint(scene),initial=task.tape.audit.digest,
                               learned=sum(r["applied"] for r in task.records),
                               delegated=int(bool(task.records)),partition="dev",**task.summary)
                    rows.append(row)
                    events.extend(ev)
                    actions.extend(dict(track=row["track"],**r) for r in task.records)
                h.write(f"matched_seeds_progress{i}.csv",rows)
    return rows,events,actions


def main():
    start = perf_counter()
    train()
    trained = perf_counter()
    roll.parallel(run,("matched_seeds_dev","matched_seeds_dev_events","matched_seeds_dev_steps"))
    roll.pack()
    for f in ("replay.zip","full.zip"):
        (h.OUT/f).rename(h.OUT/("matched_seeds_"+f))
    (h.OUT/"matched_seeds_runtime.json").write_text(json.dumps(dict(
        seconds=perf_counter()-start,training_and_validation=trained-start,development=DEVELOPMENT,
        torch=str(torch.__version__),numpy=np.__version__,updates=UPDATES,batch=BATCH,seeds=SEEDS)))


if __name__=="__main__":
    main()
