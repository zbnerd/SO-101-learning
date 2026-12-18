"""9p diagnostic. Hold just the history input at the mean Train closure context."""
import csv
from pathlib import Path
from time import sleep
from unittest.mock import patch

import numpy as np

import phase09_goal_bc as bc
from phase09_compare import parallel, rig
from phase09_goal_height import HeightAudit, Trial
from phase09_transfer import identity


def train_context(source):
    with source.open() as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f)
                        if r["split"]=="train" and r["mode"]=="fsm" and int(r["success"])})
    assert len(seeds)==17 and set(seeds)<=set(bc.SPLIT["train"])
    train = []
    for seed in seeds:
        with np.load(source.with_name(f"{seed}_close.npz")) as data:
            train.append(data["x"][6:54])
    return np.mean(train,axis=0)


def replace_history(x,context):
    y = x.copy()
    y[6:54] = context
    return y


class MeanClosure(Trial):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close":
            return super().grasp_segment(stage,goal,z,count,log)
        self.prefix = identity(np.array(self.tape.actions))
        original = bc.encode
        def change(*args):
            assert args[-1]=="close"
            return replace_history(original(*args),self.context)
        with patch.object(bc,"encode",change):
            return super().grasp_segment(stage,goal,z,count,log)


def worker(index):
    sleep(.6*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    weights = dict(np.load(source.with_name("goal.npz")))
    context = train_context(source)
    rows = []
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            a = MeanClosure(*args,seed)
            a.mode,a.model_bc,a.context = "goal",weights,context
            a.row,a.log = {},[]
            a.tape = HeightAudit(a.t,a)
            rec,tape = a.perform(home=True)
            clean = rec["end"]=="COMPLETE" and not (
                rec["unexpected"] or rec["drop"] or rec["collision"])
            result = tape.audit.result(clean)
            row = dict(seed=seed,entry=a.row["entry"],prefix=a.prefix,context=identity(context),
                       support_check=int(hasattr(a,"loads")),complete=result["complete"],
                       min_bottom_mm=1000*tape.min_gap if tape.low else None,
                       peak_load_n=tape.peak if tape.low else None,
                       last_min_n=min(a.loads[-4:]) if hasattr(a,"loads") else None)
            for key in ("reason","shape","collision","unexpected","drop","strict","transfer",
                        "physical","recontact","push_mm","qualified","trim","failure"):
                row[key] = rec.get(key)
            grip = [s for s in tape.samples if s[0]=="GRASP"]
            row["dz_mm"] = 1000*grip[-1][3][2] if grip else None
            print(row,flush=True)
            rows.append(row)
    return (rows,)


if __name__=="__main__":
    parallel(worker,("history_control",))
