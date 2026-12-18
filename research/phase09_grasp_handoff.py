"""9n. Let a frozen network control descent/closure inside the existing single-cube FSM."""
from copy import copy
import sys
from time import sleep

import numpy as np
import torch

import phase09_stream_pinch as stream
from phase09_compare import KINDS, LIMIT, ScoredStream, ScoredTask, parallel, rig
from phase09_fsm_task import Stop, arm, fb, lift
from phase09_scale_roll import FIRST, identity, policy, read

N = 6
WINDOW = {"lower":48, "close":50}


def inputs(q, previous):
    return np.stack([q,*previous[-8:][::-1]]).astype(np.float32)


class Handoff(ScoredTask):
    """Only replace a chosen segment. No access to the expert actions in the policy."""
    def connect(self, start, kind, weights, renderer, noise):
        self.tape = ScoredStream(self.t,self)
        self.start,self.kind = start,kind
        self.weights,self.renderer,self.noise = weights,renderer,noise
        self.records,self.entries = [],{}

    def grasp_segment(self, stage, goal, z, count, log):
        if stage not in WINDOW:
            return super().grasp_segment(stage,goal,z,count,log)
        t = self.t
        i = self.tape.steps//20
        prior = [x[t.qa] for x in self.tape.qpos[-8:]]
        self.entries[stage] = dict(
            frame=i, command_sha=identity(np.array(self.tape.actions)),
            history_sha=identity(inputs(t.d.qpos[t.qa],prior)), entry_z_mm=1000*t.tcp()[2])
        if self.start=="fsm" or (stage=="lower" and self.start in ("close","jaw")):
            return super().grasp_segment(stage,goal,z,count,log)

        # Exact 9i duration, 30 Hz held commands, causal rate history, no clipping.
        # Re-read vision and encoders for each command. Never use score() to continue.
        prev = np.tile(t.d.ctrl[t.ua],(3,1))
        if self.start=="jaw":
            baseline = arm.closure(self.p,prev[-1],goal,"adaptive")
            if baseline is None:
                raise Stop("close_ik")
            assert baseline.shape==(WINDOW["close"],6)
        for j in range(WINDOW[stage]):
            state = fb.Robot.read(t)
            history = inputs(state.q,[x[t.qa] for x in self.tape.qpos[-8:]])
            rgb = policy.observe(t.mj,self.renderer,t.opts,t.d)
            self.observed(rgb_frame=i+j,encoder=state.q)
            u = policy.predict(self.kind,self.weights,history,rgb,self.noise[i+j:i+j+1],0.)
            u = u.astype(float)[None]
            predicted = identity(u)
            if self.start=="jaw":
                u[0,:5] = baseline[j,:5]
            final = j+1==WINDOW[stage]
            peaks = stream.stream_rates(prev,u,final)
            why = stream.preview(self.p,state,u,goal,stage=="close",previous=prev,final=final)
            row = dict(seed=self.seed,policy=self.kind,start=self.start,stage=stage,step=j,
                       frame=i+j,rgb=identity(rgb),target=identity(u),decision=why,
                       speed=peaks[0],accel=peaks[1],jerk=peaks[2],jaw_cmd=u[0,5],
                       before_z_mm=1000*state.tcp[2],applied=0)
            self.records.append(row)
            if self.start=="jaw":
                row.update(prediction=predicted,reference_cmd=baseline[j,5])
            if why!="clear":
                raise Stop(stage+"_"+why)
            self.authorize(u,False)
            result = lift.old.execute(t,u,stage,log)
            if result!="ok":
                return result
            prev = np.vstack([prev[1:],u])
            s = log[-1]
            row.update(applied=1,z_mm=s["z"]*1000,gap_mm=s["gap_mm"],left=s["left"],right=s["right"],
                       xy_mm=1000*np.linalg.norm(np.array([s["x"],s["y"]])-goal.xy),
                       angle_deg=abs(np.degrees(arm.geo.wrap(s["axis"]-goal.yaw))))
        return "ok"


def shadow(t, camera, tape, seed, models, noise):
    """Teacher-forced spot checks. These predictions never go to a motor."""
    q = np.array(tape.qpos)
    u = np.array(tape.actions).reshape(-1,20,6)[:,-1]
    d = copy(t.d)
    out = []
    for stage in ("APPROACH","DESCEND","GRASP","TRANSPORT","PLACE","RELEASE"):
        ix = [i for i,f in enumerate(tape.frames) if f["fsm"]==stage]
        if not ix:
            continue
        for i in (ix[0],ix[len(ix)//2],ix[-1]):
            d.qpos[:] = q[i]
            d.time = tape.frames[i]["time"]
            t.mj.mj_forward(t.m,d)
            history = q[np.maximum(0,i-np.arange(9))][:,t.qa].astype(np.float32)
            rgb = policy.observe(t.mj,camera,t.opts,d)
            for kind,weights in models.items():
                target = policy.predict(kind,weights,history,rgb,noise[i:i+1],0.)
                err = np.degrees(target-u[i])
                out.append(dict(seed=seed,policy=kind,stage=stage,frame=i,rgb=identity(rgb),
                                target=identity(target.astype(float)),arm_rms_deg=np.sqrt(np.mean(err[:5]**2)),
                                jaw_error_deg=err[5],hold_rms_deg=np.sqrt(np.mean(np.degrees(history[0]-u[i])**2)),
                                rms_deg=np.sqrt(np.mean(err**2))))
    return out


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.75*index)
    models = {kind: read(kind+"_100")[1] for kind in KINDS}
    noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    summary,frames,samples = [],[],[]
    jaw_only = sys.argv[1:]==["jaw"]
    variants = ([("jaw",k) for k in models] if jaw_only else
                [("fsm","fsm")]+[(s,k) for s in WINDOW for k in models])
    with rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in range(FIRST+index,FIRST+N,3):
                reference = {}
                for start,kind in variants:
                    task = Handoff(*args,seed)
                    task.connect(start,kind,models.get(kind),camera,noise)
                    rec,tape = task.perform(home=True)
                    if start=="fsm":
                        reference = task.entries
                        if rec["end"]=="COMPLETE":
                            samples.extend(shadow(t,camera,tape,seed,models,noise))
                    entry = task.entries.get("lower" if start in ("fsm","lower") else "close",{})
                    ref = reference.get("lower" if start=="fsm" else start)
                    audit = tape.audit
                    row = dict(seed=seed,shape=rec["shape"],policy=kind,start=start,
                               same_entry=None if jaw_only else int(bool(entry) and entry==ref),**entry,
                               stop=rec["end"],reason=rec["reason"],failure=rec["failure"],
                               down=rec.get("down",0),close_entered=int("close" in task.entries),
                               approved=int(task.jaw is not None),end_grasp=task.c.grasp,
                               collision=rec["collision"],overload=int("overload" in rec["reason"]),
                               issued=sum(x["applied"] for x in task.records),steps=tape.steps)
                    if audit is not None:
                        row.update(audit.result(rec["end"]=="COMPLETE" and not (
                            rec["unexpected"] or rec["drop"] or rec["collision"])))
                    summary.append(row)
                    frames.extend(task.records)
                    print(seed,start,kind,row["issued"],row["stop"],row["reason"],flush=True)
    return summary,frames,samples


if __name__=="__main__":
    assert sys.argv[1:] in ([],["jaw"])
    prefix = "jaw" if sys.argv[1:] else "handoff"
    parallel(worker,(prefix,prefix+"_steps",prefix+"_shadow"))
