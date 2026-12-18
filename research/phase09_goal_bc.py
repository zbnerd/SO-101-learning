"""9p. Small CPU ridge BC pilot. Phase-conditioned command chunks stop before lift."""
from time import perf_counter, sleep

import numpy as np

from phase09_compare import ScoredStream, ScoredTask, h, parallel, rig
from phase09_fsm_task import Stop, arm, fb, lift
from phase09_transfer import identity

SPLIT = {"train":range(2960000,2960018),"validation":range(2961000,2961006),
         "development":range(2962000,2962006)}
ARMS = {"history":54,"goal":63,"goal_phase":65}
LENGTH = {"lower":48,"close":50}


def encode(history, xyz, yaw, width, tcp, stage):
    """No future labels. Same 9 poses as 9n, then position and symmetric axis."""
    q = np.asarray(history,float)
    if q.shape!=(9,6) or stage not in LENGTH:
        raise ValueError("invalid window")
    x = np.r_[q[0],(q[0]-q[1:]).ravel(),xyz,xyz-tcp,np.cos(2*yaw),
              np.sin(2*yaw),width,stage=="lower",stage=="close"]
    if not np.isfinite(x).all():
        raise ValueError("invalid observation")
    return x


def fit(x,y,alpha):
    mx,my = x.mean(0),y.mean(0)
    scale = np.maximum(x.std(0),1e-5)
    a = (x-mx)/scale
    w = np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]),a.T@(y-my))
    return dict(mx=mx,scale=scale,my=my,w=w)


def predict(model, x):
    n = len(model["mx"])
    return (x[..., :n]-model["mx"])/model["scale"]@model["w"]+model["my"]


class Segment(ScoredTask):
    def go(self,state):
        if state=="LIFT":
            raise Stop("segment_end")
        super().go(state)

    def adaptive(self,pre,log):
        self.confidence = pre[0].item.confidence
        self.log = log
        return super().adaptive(pre,log)

    def grasp_segment(self, stage, goal, z, count, log):
        if stage not in LENGTH:
            return super().grasp_segment(stage,goal,z,count,log)
        t = self.t
        s = fb.Robot.read(t)
        hist = np.vstack([s.q,*[q[t.qa] for q in self.tape.qpos[-8:][::-1]]])
        xyz = np.r_[goal.xy,goal.top/2]
        x = encode(hist,xyz,goal.yaw,goal.width,s.tcp,stage)
        key = f"{self.seed}_{stage}"
        if stage=="lower":
            self.row.update(prefix=identity(np.array(self.tape.actions)), frame=len(self.tape.qpos))
        if self.model_bc is None:
            frame = self.tape.steps
            sensors = np.r_[self.sim,s.q,s.velocity,s.ctrl,s.tcp,t.d.body("gripper").xquat,
                             self.first.center,self.first.confidence,self.confidence,
                             self.tape.last_force,self.tape.load]
            outcome = super().grasp_segment(stage,goal,z,count,log)
            if outcome=="ok":
                actual = np.array(self.tape.actions[frame:]).reshape(-1,20,6)
                assert len(actual)==LENGTH[stage] and np.all(actual==actual[:,-1:])
                target = np.pad(actual[:,-1]-s.ctrl,((0,50-len(actual)),(0,0)),mode="edge")
                np.savez(h.OUT/(key+".npz"),x=x,y=target.ravel(),observed=sensors,
                         actual=actual,stage=stage)
            return outcome
        tic = perf_counter()
        u = predict(self.model_bc,x).reshape(50,6)[:LENGTH[stage]]+s.ctrl
        self.row[stage+"_us"] = 1e6*(perf_counter()-tic)
        peaks = arm.rates(s.ctrl,u)
        for k,f in zip(("v","a","jerk"),peaks):
            self.row[stage+"_"+k] = f
        why = arm.preview(self.p,s,u,goal,stage=="close")
        if why!="clear":
            raise Stop(stage+"_"+why)
        self.authorize(u,False)
        return lift.old.execute(t,u,stage,log)


def run(args,seed,split,mode,weights):
    a = Segment(*args,seed)
    a.tape = ScoredStream(a.t,a)
    a.row = dict(seed=seed,split=split,mode=mode)
    a.model_bc,a.log = weights,[]
    rec,tape = a.perform(home=True)
    end = [x for x in a.log if x["stage"]=="close"][-3:]
    same = len(end)==3 and all(x["same_cube"] for x in end)
    a.row.update(reason=rec["reason"],state=rec["failure"],down=rec.get("down",0),
                 close=len(end)>0,gate=int(a.jaw is not None),same=int(same),
                 qualified=rec["qualified"],collision=rec["collision"],elapsed=rec["elapsed"],
                 sim_s=a.sim,steps=tape.steps,success=int(same and rec["reason"]=="segment_end"))
    print(a.row,flush=True)
    return a.row


def collect(index):
    sleep(.6*index)
    with rig() as args:
        return ([run(args,s,split,"fsm",None) for split,seeds in SPLIT.items()
                for s in seeds[index::3]],)


def learn():
    import csv
    with (h.OUT/"segments.csv").open() as f:
        successful = {int(r["seed"]) for r in csv.DictReader(f) if int(r["success"])}
    samples = {}
    for split,seeds in SPLIT.items():
        data = [(s,stage,np.load(h.OUT/f"{s}_{stage}.npz")) for s in seeds
                if s in successful for stage in LENGTH]
        samples[split] = data
    train = samples["train"]
    assert len(train)>=12 and len(samples["validation"])>=4
    x,y = (np.stack([v[k] for _,_,v in train]) for k in ("x","y"))
    scores,errors = [],[]
    for mode,n in ARMS.items():
        def loss(model,split):
            out = []
            for seed,stage,d in samples[split]:
                diff = np.degrees(predict(model,d["x"])-d["y"]).reshape(50,6)[:LENGTH[stage]]
                out.append(dict(mode=mode,split=split,seed=seed,stage=stage,
                                rms_deg=float(np.mean(diff**2)**.5)))
            return out

        best = np.inf
        for alpha in (.001,.1,1.,10.):
            m = fit(x[:,:n],y,alpha)
            r = np.mean([a["rms_deg"] for a in loss(m,"validation")])
            scores.append(dict(mode=mode,alpha=alpha,mean_validation_deg=r))
            if r<best:
                selected,best = m,r
        np.savez(h.OUT/(mode+".npz"),**selected)
        for split in SPLIT:
            errors.extend(loss(selected,split))
    h.write("penalty.csv",scores)
    h.write("prediction.csv",errors)


def evaluate(index):
    sleep(.6*index)
    weights = {k:dict(np.load(h.OUT/(k+".npz"))) for k in ARMS}
    with rig() as args:
        return ([run(args,s,"development",mode,m) for s in SPLIT["development"][index::3]
                 for mode,m in weights.items()],)


if __name__=="__main__":
    parallel(collect,("segments",))
    learn()
    parallel(evaluate,("goal_bc",))
