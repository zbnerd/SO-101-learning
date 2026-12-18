"""9p. Transfer-only substitution on six diagnostic starts, locked grasp command."""
from copy import copy
import json
from time import perf_counter, sleep

import cv2
import numpy as np
import torch

from phase09_compare import KINDS, LIMIT, ScoredStream, ScoredTask, parallel, rig
from phase09_fsm_task import Stop, arm
from phase09_grasp_handoff import inputs
from phase09_place_view import h, write_movie
from phase09_scale_roll import FIRST, identity, policy, read
from phase09_stream_pinch import stream_rates


def check(pl, prev, cmd, last):
    if not np.all((pl.p.lo<=cmd)&(cmd<=pl.p.hi)):
        return "range"
    if (stream_rates(prev,cmd[None],last)>arm.MAX_RATE).any():
        return "rate"
    a = pl.state.q + (prev[-1]-pl.state.ctrl)
    b = pl.state.q + (cmd-pl.state.ctrl)
    n = max(20,int(np.ceil(max(abs(b-a))/.008)))
    for q in np.linspace(a,b,n+1)[1:]:
        _,gap,alarm,_,_ = pl.inspect(q)
        if alarm or gap<=0:
            return "collision_risk"
    return ""


class Transfer(ScoredTask):
    def transport(self,plan):
        pl,u,status = super().transport(plan)
        if u is None:
            return pl,u,status
        t = self.t
        goal = np.array([self.rec["goal_"+k] for k in "xyz"])
        self.start = len(self.tape.qpos)
        self.row.update(prefix=identity(np.array(self.tape.actions)),entry=self.start,
                        budget=len(u),goal_mm=1000*np.linalg.norm(goal-t.tcp()))
        if self.kind=="fsm":
            return pl,u,status
        self.go("TRANSPORT")
        self.tape.stage = "transfer"
        prev = np.tile(t.d.ctrl[t.ua],(3,1))
        for j in range(len(u)):
            i = self.start+j
            history = inputs(t.d.qpos[t.qa],[x[t.qa] for x in self.tape.qpos[-8:]])
            rgb = policy.observe(t.mj,self.camera,t.opts,t.d)
            self.observed(frame=i,encoder=history[0])
            tic = perf_counter()
            cmd = policy.predict(self.kind,self.weights,history,rgb,self.noise[i:i+1],0.).astype(float)
            ms = 1000*(perf_counter()-tic)
            self.trace.append(dict(seed=self.seed,policy=self.kind,step=j,ms=ms,
                                   err_mm=1000*np.linalg.norm(t.tcp()-goal),jaw=cmd[-1],
                                   locked=prev[-1,-1]))
            cmd[-1] = prev[-1,-1]
            reason = check(pl,prev,cmd,j+1==len(u))
            if reason:
                raise Stop(reason)
            self.authorize(cmd[None])
            for k in range(1,21):
                t.d.ctrl[t.ua] = prev[-1]+(cmd-prev[-1])*k/20
                t.mj.mj_step(t.m,t.d)
                if self.tape.load>.02:
                    raise Stop("premature_support")
            t.mj.mj_forward(t.m,t.d)
            prev = np.vstack([prev[1:],cmd])
        self.row["arrival_mm"] = 1000*np.linalg.norm(t.tcp()-goal)
        self.row["passed"] = int(self.row["arrival_mm"]<=5 and max(abs(t.d.qvel[t.va]))<=.02)
        raise Stop("transfer_end")


def film(task, row):
    t,r = task.t,task.r
    d = copy(t.d)
    data = task.tape.qpos[task.start:task.start+row["budget"]]
    if task.kind!="fsm":
        data = list(data)+[t.d.qpos.copy()]
    frames = []
    for i in sorted(set(range(0,len(data),2))|{len(data)-1}):
        d.qpos[:] = data[i]
        t.mj.mj_forward(t.m,d)
        r.update_scene(d,camera="front",scene_option=t.opts)
        im = cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
        panel = cv2.resize(im,(384,288))
        final = i==len(data)-1
        caption = row["reason"] if final and not row["passed"] else ("ARRIVED" if final else "TRANSFER")
        cv2.rectangle(panel,(0,0),(383,30),(25,24,24),-1)
        cv2.putText(panel,f"{task.kind.upper()}   {i/30:.2f}s   {caption}",(9,21),
                    cv2.FONT_HERSHEY_SIMPLEX,.53,(90,110,255) if final and not row["passed"]
                    else (200,255,210),1,cv2.LINE_AA)
        frames.append(panel)
    return frames


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.75*index)
    models = {k:read(k+"_100")[1] for k in KINDS}
    noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    rows,steps = [],[]
    with rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in range(FIRST+index,FIRST+6,3):
                streams = []
                for kind in ["fsm",*models]:
                    a = Transfer(*args,seed)
                    a.tape = ScoredStream(t,a)
                    a.kind,a.weights,a.noise,a.camera = kind,models.get(kind),noise,camera
                    a.trace,a.row = [],dict(seed=seed,policy=kind,passed=0)
                    rec,tape = a.perform(home=True)
                    row = a.row
                    if kind=="fsm":
                        reference = row["prefix"]
                        row.update(passed=rec["transfer"],arrival_mm=rec.get("arrival_mm"))
                    assert row["prefix"]==reference
                    row.update(reason=rec["reason"],issued=min(row["budget"],tape.steps//20-a.start),
                               collision=rec["collision"],elapsed=rec["elapsed"])
                    rows.append(row)
                    steps.extend(a.trace)
                    print(row,flush=True)
                    if seed==FIRST:
                        streams.append(film(a,row))
                if streams:
                    meta = write_movie("transfer_compare",streams)
                    (h.OUT/"video.json").write_text(json.dumps(dict(seed=seed,**meta)))
    return rows,steps


if __name__=="__main__":
    parallel(worker,("transfer","transfer_steps"))
