"""9p private Kaggle CPU. Capture existing safe controllers without changing dispatch."""
import hashlib
from pathlib import Path
from time import sleep

import numpy as np
import torch

from phase09_compare import LIMIT, ScoredStream, h, parallel, rig
from phase09_goal_history import MeanClosure, Trial, train_context
from phase09_goal_residual import JawResidual
from phase09_grasp_handoff import Handoff
from phase09_scale_roll import policy, read

SEEDS = {
    "fsm": (2963000,2963001), "bc": (2963000,2963001), "act": (2963000,2963001),
    "diffusion": (2951004,2951000), "goal": (2964001,2964000),
    "goal_history": (2964001,2964000), "residual": (2962000,2962001)
}


class Recorder(ScoredStream):
    """One sensor reading per completed control interval. The supervisor still sees all steps."""
    def __init__(self,t,manager):
        super().__init__(t,manager)
        self.forces = []

    def mj_step(self,m,d):
        super().mj_step(m,d)
        if d is self.t.d and self.steps%20==0:
            self.forces.append([*self.last_force,self.load])


def configure(args,camera,noise,seed,kind):
    if kind in ("goal","goal_history"):
        source, = Path("/kaggle/input").rglob("segments.csv")
        task = (Trial if kind=="goal" else MeanClosure)(*args,seed)
        task.mode,task.model_bc = "goal",dict(np.load(source.with_name("goal.npz")))
        if kind=="goal_history":
            task.context = train_context(source)
    elif kind=="residual":
        source, = Path("/kaggle/input").rglob("correction.npz")
        task = JawResidual(*args,seed)
        task.mode,task.weights = "residual",dict(np.load(source))
    else:
        task = Handoff(*args,seed)
        weights = None if kind=="fsm" else read(kind+"_100")[1]
        task.connect("fsm" if kind=="fsm" else "jaw",kind,weights,camera,noise)
    task.row,task.log = {},[]
    task.tape = Recorder(task.t,task)
    return task


def capture(task,kind):
    t = task.t
    rec,tape = task.perform(home=True)
    clean = rec["end"]=="COMPLETE" and not (rec["unexpected"] or rec["drop"] or rec["collision"])
    result = tape.audit.result(clean)
    b = t.d.body(rec["shape"])
    addr = t.m.jnt_qposadr[t.m.joint("block_free").id]
    q = np.array([*tape.qpos,t.d.qpos.copy()])
    n = len(tape.frames)
    assert n==len(tape.audit.rows)==len(tape.forces) and n*20==tape.steps
    # State 0 before motion, then end of each 20-substep interval. No action at terminal.
    velocity = np.vstack([*tape.qvel,t.d.qvel[t.va]])
    commands = np.array(tape.actions).reshape(n,20,6)
    audit = np.array([[x["both"],x["lift"],x["seated"],x["home"]] for x in tape.audit.rows])
    states = [f["fsm"] for f in tape.frames]+[rec["end"]]
    assert np.isfinite(q).all()
    path = h.OUT/f"{kind}_{task.seed}.npz"
    np.savez_compressed(path,q=q[:,t.qa],velocity=velocity,commands=commands,
                        cube=q[:,addr:addr+7],bin=np.r_[b.xpos,b.xquat],state=states,
                        time=np.arange(n+1)*t.m.opt.timestep*20,
                        sensor=np.array(tape.forces),audit=audit,complete=result["complete"])
    targets = [r["target"] for r in getattr(task,"records",[]) if r["applied"]]
    entry = getattr(task,"entries",{})
    tail = [x for x in task.log if x["stage"]=="close"][-3:]
    pair = len(tail)==3 and all(x["same_cube"] for x in tail)
    row = dict(seed=task.seed,policy=kind,shape=rec["shape"],stop=rec["end"],
               reason=rec["reason"],strict=rec["strict"],collision=rec["collision"],
               drop=rec["drop"],steps=tape.steps,qualified=rec["qualified"],
               entry=entry.get("lower",{}).get("command_sha",task.row.get("entry","")),
               prefix=entry.get("close",{}).get("command_sha",getattr(task,"prefix",task.row.get("prefix",""))),
               issued=len(targets),target_sha=hashlib.sha256("".join(targets).encode()).hexdigest(),
               peak_n=max((x["peak_n"] for x in task.log),default=0.),
               segment=int(pair and rec["reason"]=="segment_end"),
               push_mm=rec.get("push_mm"),context=task.context.shape[0] if kind=="goal_history" else 0,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**result)
    print(path.name,rec["end"],rec["reason"],flush=True)
    return row


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.75*index)
    noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    jobs = [(k,s) for k,seeds in SEEDS.items() for s in seeds]
    with rig() as args:
        with args[0].mj.Renderer(args[0].m,height=96,width=128) as camera:
            return ([capture(configure(args,camera,noise,s,k),k) for k,s in jobs[index::3]],)


if __name__=="__main__":
    parallel(worker,("view_check",))
