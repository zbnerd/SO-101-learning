"""Post-test diagnostics on disjoint development scenes. Stop at planning."""
import json
import platform
from time import sleep
from unittest.mock import patch

import numpy as np
import torch
import phase09_place as place
from phase09_range_layout import START, scene
from phase09_range import measure, rig, parallel, h, Stop
from phase09_sight_task import Sight, view


class Probe(Sight):
    def transport(self,plan):
        self.go("PLAN_TRANSPORT")
        t = self.t
        start = t.d.qpos.copy()
        index = 401+self.c.retries["VERIFY_DESTINATION"]
        packets = view.acquire(t,self.r,self.seed,index,view.SETS["TSS"])
        boxes = place.boxes
        chosen = self.readings[-1]["selected"]
        for camera in ("top","minus","plus"):
            data,estimate = packets[camera][:2]
            # Hold the fused goal, all margins, the hand and the other sensors fixed.
            # No alternative trajectory is authorized or executed, including on a veto.
            with patch.object(place,"boxes",lambda _,b: boxes(data,b)):
                pl,_,status = plan("B")
            if pl is None:
                self.shadow.append(dict(seed=self.seed,camera=camera,status=status,chosen=chosen))
                continue
            _,low,alarm,_,_ = pl.inspect(pl.state.q)
            log = self.plans[-1]
            # Audit only after planning. Never send object identity to the planner.
            cube = t.d.body("block").xpos
            gap = min((np.linalg.norm(cube[:2]-xy) for xy,_,_ in pl.obstacles),default=None)
            self.shadow.append(dict(seed=self.seed,chosen=chosen,camera=camera,
                detector=estimate[1],status=status,goal_z=log["goal_z"],planned=log["planned"],
                clear_mm=log.get("clear_mm"),nboxes=len(pl.obstacles),
                near_mm=1000*gap if gap is not None else None,start_mm=1000*low,
                self_contact=alarm,elapsed_ms=log["plan_ms"],stamp=self.sim))
            assert np.array_equal(start,t.d.qpos)
        raise Stop("diagnostic_only")


def worker(index):
    torch.set_num_threads(1)
    sleep(.5*index)
    trials,rows = [],[]
    with rig() as args:
        if not index:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job="sight-probe",
                mujoco=args[0].mj.__version__,python=platform.python_version(),
                numpy=np.__version__,dt=args[0].m.opt.timestep)))
        for s in range(3151000+index,3151012,3):
            with patch.dict(START,oA=3151000):
                layout = scene("oA",s)
            a = Probe(args,s,"E")
            a.shadow = []
            row,_ = measure(a,layout,"probe","E")
            assert not row["transfer"] and not row["complete"]
            trials.append(row)
            rows.extend(a.shadow)
    return trials,rows


if __name__=="__main__":
    parallel(worker,("trials","plans"))
