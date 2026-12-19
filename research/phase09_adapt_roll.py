"""Private 9r-d closed-loop pilot. Reuse 9q-e's shared jaw handoff and every veto."""
import json
import sys
from time import sleep
from unittest.mock import patch

import torch

from phase09_adapt import h, policy, models, KINDS, MODES, SEED
from phase09_payload_eval import Task, rig, measure, parallel, pack
from phase09_payload_protocol import old, fingerprint
from phase09_range import Record


def restore(k, path, sha, split):
    assert policy.digest(path)==sha
    item = torch.load(path,map_location="cpu",weights_only=True)
    assert item["kind"]==k and item["units"]=="rad" and item["split"]==split
    assert item["training"]["mode"] in MODES
    model = models.make("video",k)
    model.load_state_dict(item["state_dict"],strict=True)
    return {k:(model.eval(),item["stats"],item["training"])}


def candidates(job):
    if job=="pilot":
        report = json.loads((h.OUT/"pilot.json").read_text())
        import csv
        with (h.OUT/"pilot.csv").open() as f:
            lookup = {(r["kind"],r["mode"]):r["sha256"] for r in csv.DictReader(f)}
        for k in KINDS:
            for key in ("scratch",report["selected"][k]["mode"]):
                label = k+"_"+key
                yield label,k,restore(k,h.OUT/(label+".pt"),lookup[k,key],report["sim"]["split_sha256"])
    else:
        card, = policy.INPUT.rglob("adapt_gpu.json")
        doc = json.loads(card.read_text())
        for item in doc["rollout"]:
            label,k = item["name"],item["kind"]
            yield label,k,restore(k,card.with_name(label+".pt"),item["sha256"],item["split"])


@torch.inference_mode()
def worker(i, seeds=None):
    torch.set_num_threads(1)
    sleep(.6*i)
    job = sys.argv[1]
    variants = [("classical",None,None),*candidates(job)]
    if seeds is None:
        first = 3301000 if job=="pilot" else 3302000
        seeds = range(first, first+6)
    batch = seeds[i::3]
    noise = torch.randn(900,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    rows,events,actions = [],[],[]
    with rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in batch:
                with patch.dict(old.START,{"narrow":seeds[0]}):
                    scene = old.layout("narrow",seed)
                for label,k,weights in variants:
                    task = Task(args,seed,"E",{},camera)
                    if k:
                        task.connect("jaw",k,weights,camera,noise)
                        task.tape = Record(t,task)
                    row,ev = measure(task,scene,"narrow",label)
                    row.update(scene=fingerprint(scene),initial=task.tape.audit.digest,
                               learned=sum(r["applied"] for r in task.records),
                               delegated=int(bool(task.records)),**task.summary)
                    rows.append(row)
                    events.extend(ev)
                    actions.extend(dict(track=row["track"],**r) for r in task.records)
                    if job == "dose":
                        print(f"worker {i} {len(rows)}/{len(batch)*len(variants)} {seed} {label} "
                              f"{row['stop']} {row['reason']}", flush=True)
                h.write(f"progress{i}.csv",rows)
    return rows,events,actions


if __name__=="__main__":
    parallel(worker,("trials","events","steps"))
    pack()
