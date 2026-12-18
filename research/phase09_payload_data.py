"""Collect only causal segment inputs and applied labels. End after hold, before carry."""
from time import sleep
import json
import numpy as np
import torch
from phase09_sight_task import Sight
from phase09_range import h,rig,parallel,measure,Stop,fb
from phase09_payload_protocol import layout,development,fingerprint
from phase09_goal_bc import encode,LENGTH


def sample(a,stage,goal):
    t = a.t
    s = fb.Robot.read(t)
    hist = np.vstack([s.q,*[q[t.qa] for q in a.tape.qpos[-8:][::-1]]])
    return encode(hist,np.r_[goal.xy,goal.top/2],goal.yaw,goal.width,s.tcp,stage),s


class Expert(Sight):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage not in LENGTH:
            return super().grasp_segment(stage,goal,z,count,log)
        x,s = sample(self,stage,goal)
        frame = self.tape.steps
        status = super().grasp_segment(stage,goal,z,count,log)
        if status=="ok":
            moves = np.array(self.tape.actions[frame:]).reshape(-1,20,6)
            assert len(moves)==LENGTH[stage] and np.all(moves==moves[:,-1:])
            y = np.pad(moves[:,-1]-s.ctrl,((0,50-len(moves)),(0,0)),mode="edge")
            self.samples[stage] = np.r_[x,s.ctrl,y.ravel()]
        return status

    def transport(self,plan):
        raise Stop("segment_end")


def worker(index):
    torch.set_num_threads(1)
    sleep(.5*index)
    rows = []
    with rig() as args:
        if not index:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,
                numpy=np.__version__,split="expert segment, hold confirmation")))
        for split in ("train","val","offline"):
            for group,s in list(development(split))[index::3]:
                a = Expert(args,s,"E")
                a.samples = {}
                scene = layout(group,s)
                row,_ = measure(a,scene,group,"expert")
                ok = (row["hold"] and row["gate"] and row["bilateral"] and row["hold9j"] and
                      row["qualified"] and not any(row[k] for k in ("unexpected","collision","drop")))
                row.update(split=split,accepted=int(bool(ok)),scene=fingerprint(scene))
                if ok:
                    assert set(a.samples)==set(LENGTH)
                    np.savez(h.OUT/f"expert_{s}.npz",**a.samples)
                rows.append(row)
                h.write(f"progress{index}.csv",rows)
    return rows,


if __name__=="__main__":
    parallel(worker,("experts",))
