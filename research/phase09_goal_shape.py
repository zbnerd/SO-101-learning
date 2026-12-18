"""9p post-test diagnostic. Toggle destination shape, hold seed and model fixed."""
from pathlib import Path
from time import sleep

import numpy as np

from phase09_compare import ScoredStream, h, parallel, rig
from phase09_goal_residual import Paired

REPLAY = {2964001,2964003,2964007,2964009,2964011}
FIELDS = """end reason transfer qualified physical strict push_mm turn_deg relative_mm
width_mm gap_mm arr_floor low_z trim load slip_mm carry_turn_deg step_bound loss
late_gap pred_body pred_right floor_mm wall_mm proxy_alarm drop unexpected collision""".split()


class Shape(Paired):
    def support(self,loads):
        super().support(loads)
        self.row.update(last_min=min(loads[-4:]),last_max=max(loads[-4:]))


def worker(index):
    sleep(.7*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    model = dict(np.load(source.with_name("goal.npz")))
    rows = []
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            for flip in ([1,0] if seed in REPLAY else [1]):
                a = Shape(*args,seed)
                a.rec["shape"] = ("round_bin","square_bin")[(seed+flip)%2]
                a.mode,a.model_bc = "goal",model
                a.tape = ScoredStream(a.t,a)
                a.row,a.log = dict(seed=seed,flip=flip,shape=a.rec["shape"]),[]
                rec,tape = a.perform(home=True)
                result = tape.audit.result(rec["end"]=="COMPLETE" and not (
                    rec["unexpected"] or rec["drop"] or rec["collision"]))
                row = dict(**a.row,complete=result["complete"],**{k:rec.get(k) for k in FIELDS})
                print(row,flush=True)
                rows.append(row)
    return (rows,)


if __name__=="__main__":
    parallel(worker,("shape",))
