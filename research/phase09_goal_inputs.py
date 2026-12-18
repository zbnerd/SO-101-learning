"""9p. Compare the same frozen BC closure after two descents. Attribute commanded FK only."""
from math import comb
from pathlib import Path
from time import sleep

import numpy as np

from phase09_compare import ScoredStream, ScoredTask, parallel, rig
from phase09_fsm_task import Stop, arm, fb
from phase09_goal_bc import encode, predict
from phase09_goal_height import Trial
from phase09_transfer import identity

GROUPS = ("ctrl","q","history","xyz","relative","axis_width")


class Capture(Trial):
    def go(self,state):
        if state=="VERIFY_GRASP":
            raise Stop("capture_end")
        super().go(state)

    def grasp_segment(self,stage,goal,z,count,log):
        if stage=="lower" and self.mode=="close":
            self.row["entry"] = identity(np.array(self.tape.actions))
            return ScoredTask.grasp_segment(self,stage,goal,z,count,log)
        if stage!="close":
            return super().grasp_segment(stage,goal,z,count,log)
        s = fb.Robot.read(self.t)
        hist = np.stack([s.q,*[q[self.t.qa] for q in self.tape.qpos[-8:][::-1]]])
        self.x = encode(hist,np.r_[goal.xy,goal.top/2],goal.yaw,goal.width,s.tcp,stage)[:63]
        self.base = s.ctrl.copy()
        result = super().grasp_segment(stage,goal,z,count,log)
        self.commands = np.array(self.tape.actions[-1000:]).reshape(50,20,6)[:,-1]
        np.testing.assert_allclose(self.commands,
            self.base+predict(self.model_bc,self.x).reshape(50,6),atol=1e-10,rtol=0)
        self.real_z = 1000*self.t.tcp()[2]
        return result


def shapley(values,n):
    """Exact group Shapley values for a scalar function on all 2**n subsets."""
    return np.array([sum((values[i|(1<<k)]-values[i])/(n*comb(n-1,i.bit_count()))
                        for i in range(1<<n) if not i&(1<<k)) for k in range(n)])


def explain(a,b,w):
    dx = (b.x-a.x)/w["scale"]
    # Group contributions to all 50 x 6 commands. Local pose is a function of q.
    bounds = (0,6,54,57,60,63)
    parts = [np.broadcast_to(b.base-a.base,(50,6))]
    for i,j in zip(bounds,bounds[1:]):
        parts.append((dx[i:j]@w["w"][i:j]).reshape(50,6))
    err = abs(a.commands+sum(parts)-b.commands).max()
    assert err<1e-10
    # Only compute FK after both trials. No mixed command is ever applied.
    n = len(parts)
    z = []
    for mask in range(1<<n):
        q = a.commands[-1]+sum(v[-1] for k,v in enumerate(parts) if mask&(1<<k))
        z.append(1000*arm.pose(a.p,q)[0][2])
    phi = shapley(z,n)
    assert abs(sum(phi)-(z[-1]-z[0]))<1e-9
    return dict(seed=a.seed,entry=a.row["entry"],sum_error_rad=err,
                ctrl_z_mm=z[0],goal_z_mm=z[-1],delta_mm=z[-1]-z[0],
                measured_mm=b.real_z-a.real_z,**{k+"_mm":v for k,v in zip(GROUPS,phi)})


def worker(index):
    sleep(.6*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    weights = dict(np.load(source.with_name("goal.npz")))
    rows = []
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            trials = []
            for mode in ("close","goal"):
                a = Capture(*args,seed)
                a.mode,a.model_bc = mode,weights
                a.row,a.log = {},[]
                a.tape = ScoredStream(a.t,a)
                rec,_ = a.perform(home=True)
                assert rec["reason"]=="capture_end"
                trials.append(a)
            assert trials[0].row["entry"]==trials[1].row["entry"]
            rows.append(explain(*trials,weights))
    return (rows,)


if __name__=="__main__":
    parallel(worker,("inputs",))
