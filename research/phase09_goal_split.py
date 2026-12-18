"""Post-test stage swap. Frozen controller, same starts, no fallback or target adjustment."""
from pathlib import Path
from time import sleep

import numpy as np

from phase09_compare import ScoredTask, parallel, rig
from phase09_goal_height import HeightAudit, Trial, report
from phase09_transfer import identity


class Swap(Trial):
    def grasp_segment(self, stage, goal, z, count, log):
        if stage=="lower":
            self.row["entry"] = identity(np.array(self.tape.actions))
        if stage==self.mode:
            return super().grasp_segment(stage,goal,z,count,log)
        return ScoredTask.grasp_segment(self,stage,goal,z,count,log)


def worker(index):
    sleep(.6*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    weights = dict(np.load(source.with_name("goal.npz")))
    summary,events = [],[]
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            for stage in ("lower","close"):
                a = Swap(*args,seed)
                a.mode,a.model_bc = stage,weights
                a.row,a.log = {},[]
                a.tape = HeightAudit(a.t,a)
                rec,tape = a.perform(home=True)
                clean = rec["end"]=="COMPLETE" and not (
                    rec["unexpected"] or rec["drop"] or rec["collision"])
                if hasattr(a,"loads"):
                    row,samples = report(a,rec,tape.audit.result(clean)["complete"])
                    events.extend(samples)
                else:
                    row = dict(seed=seed,mode=stage,shape=rec["shape"],entry=a.row.get("entry"),
                               reason=rec["reason"],complete=0,qualified=rec["qualified"])
                for key in ("collision","unexpected","drop","strict","transfer","physical",
                            "recontact","down","failure"):
                    row[key] = rec.get(key)
                row.update(support_check=int(hasattr(a,"loads")),lift_start=int(a.jaw is not None))
                print(row,flush=True)
                summary.append(row)
    return summary,events


if __name__=="__main__":
    parallel(worker,("swap_trials","swap_events"))
