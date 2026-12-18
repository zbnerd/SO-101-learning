"""9p-f. Learn the correction to the fixed 28 mm classical closure on Train only."""
import csv
from pathlib import Path
from time import sleep

import numpy as np

from phase09_compare import ScoredTask, h, parallel, rig
from phase09_fsm_task import Stop, arm, fb, lift
from phase09_goal_bc import SPLIT, Segment, fit, predict
from phase09_transfer import identity


def template(start, intercept, squeeze):
    # The exact gripper schedule in pinch.closure for a nominal width.
    return np.r_[start+(intercept-start)*arm.ramp(24),np.full(8,intercept),
                 intercept+(squeeze-intercept)*arm.ramp(10),np.full(8,squeeze)]


def learn():
    source, = Path("/kaggle/input").rglob("segments.csv")
    with source.open() as f:
        valid = {int(r["seed"]) for r in csv.DictReader(f) if int(r["success"])}
    with rig() as args:
        p = args[2]
        intercept,squeeze = (arm.angle_for(p,w) for w in (.028,.0264))
    data = []
    for split in ("train","validation"):
        for seed in SPLIT[split]:
            if seed not in valid:
                continue
            with np.load(source.with_name(f"{seed}_close.npz")) as d:
                start = d["observed"][18]
                base = template(start,intercept,squeeze)
                data.append((seed,split,d["x"][62],d["actual"][:,-1,5]-base))
    x = np.array([[w] for s,k,w,y in data if k=="train"])
    y = np.array([y for s,k,w,y in data if k=="train"])
    assert len(x)>=6 and np.ptp(x)>1e-7 and abs(y).max()>1e-6
    model = fit(x,y,.1)
    np.savez(h.OUT/"correction.npz",**model)
    rows = []
    for s,k,w,y in data:
        diff = y-predict(model,np.array([w]))
        rows.append(dict(seed=s,split=k,width_mm=w*1000,nominal_deg=np.degrees(np.mean(y*y)**.5),
                         residual_deg=np.degrees(np.mean(diff*diff)**.5)))
    h.write("residual_fit.csv",rows)
    val = [r for r in rows if r["split"]=="validation"]
    return len(val)>=3 and sum(r["residual_deg"]-r["nominal_deg"] for r in val)<0


class JawResidual(Segment):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close":
            # Bypass the sample writer and use the frozen FSM approach and descent.
            return ScoredTask.grasp_segment(self,stage,goal,z,count,log)
        self.row.update(prefix=identity(np.array(self.tape.actions)),width_mm=goal.width*1000)
        s = fb.Robot.read(self.t)
        u = arm.closure(self.p,s.ctrl,goal,"center")
        if u is None:
            raise Stop("close_ik")
        np.testing.assert_allclose(u[:,5],template(s.ctrl[5],arm.angle_for(self.p,.028),
                                                   arm.angle_for(self.p,.0264)),atol=1e-10)
        if self.mode=="residual":
            u[:,5] += predict(self.weights,np.array([goal.width]))
        self.row.update(final_cmd=u[-1,5])
        why = arm.preview(self.p,s,u,goal,True)
        if why!="clear":
            raise Stop("close_"+why)
        self.authorize(u,False)
        return lift.old.execute(self.t,u,stage,log)


def worker(index):
    sleep(.6*index)
    rows = []
    weights = dict(np.load(h.OUT/"correction.npz"))
    with rig() as args:
        for seed in SPLIT["development"][index::3]:
            for mode in ("nominal","residual"):
                a = JawResidual(*args,seed)
                a.mode,a.weights,a.row,a.log = mode,weights,dict(seed=seed,mode=mode),[]
                rec,tape = a.perform(home=True)
                end = [r for r in a.log if r["stage"]=="close"][-3:]
                same = len(end)==3 and all(r["same_cube"] for r in end)
                a.row.update(reason=rec["reason"],collision=rec["collision"],qualified=rec["qualified"],
                             peak_n=max((x["peak_n"] for x in a.log),default=0.),
                             success=int(same and rec["reason"]=="segment_end"))
                rows.append(a.row)
    return (rows,)




class Paired(Segment):
    def go(self,state):
        if self.mode=="history" and state=="LIFT":
            raise Stop("segment_end")
        ScoredTask.go(self,state)

    def grasp_segment(self,stage,goal,z,count,log):
        if stage=="lower":
            self.row.update(entry=identity(np.array(self.tape.actions)))
        if self.mode=="fsm":
            return ScoredTask.grasp_segment(self,stage,goal,z,count,log)
        return super().grasp_segment(stage,goal,z,count,log)


def independent(index):
    from phase09_compare import ScoredStream
    sleep(.6*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    weights = {k:dict(np.load(source.with_name(k+".npz"))) for k in ("history","goal")}
    rows = []
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            for mode in ("fsm","history","goal"):
                a = Paired(*args,seed)
                a.tape = ScoredStream(a.t,a)
                a.mode,a.model_bc = mode,weights.get(mode)
                a.row,a.log = dict(seed=seed,mode=mode,entry=""),[]
                rec,tape = a.perform(home=True)
                if mode=="fsm":
                    reference = a.row["entry"]
                assert reference==a.row["entry"]
                end = [r for r in a.log if r["stage"]=="close"][-3:]
                same = len(end)==3 and all(r["same_cube"] for r in end)
                row = dict(**a.row,stop=rec["end"],reason=rec["reason"],shape=rec["shape"],
                           down=rec.get("down",0),same=int(same),gate=int(a.jaw is not None),
                           ready=int(any(e["state"]=="LIFT" for e in a.events) or
                                     rec["reason"]=="segment_end"),qualified=rec["qualified"],
                           collision=rec["collision"],overload=rec.get("overload",0),
                           retries=rec["retries"],fallback=0,wall_s=rec["elapsed"],sim_s=a.sim,
                           v_peak=rec["v_peak"],a_peak=rec["a_peak"])
                if mode!="history":
                    clean = rec["end"]=="COMPLETE" and not (
                        rec["unexpected"] or rec["drop"] or rec["collision"])
                    row.update(transfer=rec["transfer"],strict=rec["strict"],drop=rec["drop"],
                               recontact=rec.get("recontact",0),unexpected=rec["unexpected"],
                               physical=rec["physical"],**tape.audit.result(clean))
                print(row,flush=True)
                rows.append(row)
    return (rows,)


if __name__=="__main__":
    if learn():
        parallel(worker,("residual",))
    parallel(independent,("goal_test",))
