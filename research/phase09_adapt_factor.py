"""9r-d. Complete the 2x2 matched initialization / mixing comparison on pilot fixtures."""
import json
import sys
from unittest.mock import patch

import torch

import phase09_adapt_roll as roll
from phase09_adapt_probe import ablate
from phase09_adapt import (SEED, fit, h, initialize, metrics, models,
                           policy, save, scale, source)


def train():
    torch.set_num_threads(3)
    data,split = scale.read(5,"cpu")
    real = models.read("video","cpu")
    key = "diffusion"
    init = source(key)[0].state_dict()
    rows,curves,probes = [],[],[]
    for mode in ("full","random_mix"):
        net,meta = initialize(key,"full" if mode=="full" else "scratch",init,SEED)
        losses = fit(key,"full" if mode=="full" else "mix",net,data,real,SEED)
        curves.extend(dict(r,mode=mode) for r in losses)
        label = key+"_"+mode
        row = dict(kind=key,mode=mode,split=split["split_sha256"],**meta,
                   **metrics(net,key,data,data["val"][::16],data["stats"]))
        row["sha256"] = save(net,key,split,data["stats"],row,h.OUT/(label+".pt"))
        probes.extend(ablate(net,key,mode,data))
        rows.append(row)
        print("factor",label,row,flush=True)
    h.write("factor_probe.csv",probes)
    h.write("factor_curve.csv",curves)
    (h.OUT/"factor.json").write_text(json.dumps(rows,allow_nan=False,indent=2))


def controls(job):
    assert job=="pilot"
    for item in json.loads((h.OUT/"factor.json").read_text()):
        kind = item["kind"]
        name = kind+"_"+item["mode"]
        path = h.OUT/(name+".pt")
        assert policy.digest(path)==item["sha256"]
        ck = torch.load(path,map_location="cpu",weights_only=True)
        assert ck["split"]==item["split"] and ck["units"]=="rad"
        assert ck["training"]["mode"]==item["mode"]
        net = models.make("video",kind)
        net.load_state_dict(ck["state_dict"],strict=True)
        yield name,kind,{kind:(net.eval(),ck["stats"],ck["training"])}


def run(i):
    # Also repeat the common reference from HOME to check the second CPU session.
    with patch.object(roll,"candidates",controls):
        return roll.worker(i)


if __name__=="__main__":
    if sys.argv[1]=="fit":
        train()
    elif sys.argv[1]=="pilot":
        roll.parallel(run,("factor_trials","factor_events","factor_steps"))
        roll.pack()
        for f in ("replay.zip","full.zip","progress0.csv","progress1.csv","progress2.csv"):
            (h.OUT/f).rename(h.OUT/("factor_"+f))
    else:
        raise ValueError(sys.argv[1])
