"""Kaggle CPU. Paired 9o/9p closed loops, no new fitting or changed motion limits."""
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from phase09_compare import Audit, ScoredStream, LIMIT, h, parallel, rig, bins
from phase09_fsm_task import Stop, cam, fb
from phase09_goal_history import Trial, MeanClosure, train_context
from phase09_grasp_handoff import Handoff
from phase09_scale_roll import policy, read, identity
from phase09_range_layout import scene, jobs, POLICIES

CONTEXT = "499ebac2df98602c000268df001a2d00522aa082d7dfccc5fc22e9f4373d3aef"


class Record(ScoredStream):
    """A stop between two samples must not round the episode up to a full frame."""
    def __init__(self,t,agent):
        super().__init__(t,agent)
        self.forces = []
        self.peak = 0.
        self.states = []
        self.start_xyz = t.d.body("block").xpos.copy()
        self.push = 0.
        self.peak_slip = None

    def mj_step(self,m,d):
        if d is not self.t.d:
            return super().mj_step(m,d)
        state = self.manager.c.state
        before = self.steps
        try:
            super().mj_step(m,d)
        finally:
            if self.steps>before:
                if before%20==0:
                    self.states.append(state)
                self.peak = max(self.peak,*self.last_force)
                if state=="GRASP":
                    self.push = max(self.push,1000*np.linalg.norm(d.body("block").xpos-self.start_xyz))
                if self.steps%20==0:
                    if len(self.audit.rows)<self.steps//20:
                        self.audit.sample()
                    self.forces.append([*self.last_force,self.load])
                    if state in ("GRASP","LIFT","VERIFY_HOLD","TRANSPORT"):
                        rel = d.body("gripper").xmat.reshape(3,3).T@(d.body("block").xpos-self.t.tcp())
                        if state=="GRASP":
                            self.held = rel
                        elif hasattr(self,"held"):
                            self.peak_slip = max(self.peak_slip or 0.,1000*np.linalg.norm(rel-self.held))


def preflight(a):
    """3b. Observe all visible obstacles. No dispatch, even if the preview passes."""
    t,r,s = a.t,a.r,a.seed
    a.go("OBSERVE")
    _,(b,status) = bins.observe(t,r,s,0)
    a.go("SELECT_TARGET")
    obs,items,why = cam.servo.initial(t,r,a.model,s,"block")
    a.rec.update(bin_view=status,objects="|".join(x.class_name+"="+x.status for x in items))
    if obs is None:
        raise Stop("target_"+why)
    a.go("ESTIMATE_POSE")
    a.observed(anchor=obs)
    if b is None or status!="clear" or not any(x.class_name==b.name for x in items):
        raise Stop("bin_"+status)
    if len(items)!=5:
        raise Stop("incomplete_scene")
    a.go("PLAN_GRASP")
    options = cam.geo.proposals(obs)
    a.go("PLAN_APPROACH")
    u,_,why = cam.route(a.p,fb.Robot.read(t),items,options)
    a.rec["preview"] = int(u is not None)
    raise Stop("preview_only" if u is not None else "approach_"+why)


class Observe:
    """Record state at the same dispatch boundaries for all four controllers."""
    def prepare(self):
        self.tape.start_xyz = self.t.d.body("block").xpos.copy()
        if self.preview_only:
            self.tape.audit = Audit(self.t,self.rec["shape"])
            preflight(self)
        return super().prepare()

    def grasp_segment(self,stage,goal,z,count,log):
        if stage=="close":
            self.before_close = identity(np.array(self.tape.actions))
            self.close_index = self.tape.steps
        return super().grasp_segment(stage,goal,z,count,log)


class Classical(Observe,Handoff):
    pass


class Goal(Observe,Trial):
    pass


class Corrected(Observe,MeanClosure):
    pass


def build(args,camera,models,seed,kind):
    cls = {"goal":Goal,"goal_history":Corrected}.get(kind,Classical)
    a = cls(*args,seed)
    if cls is Classical:
        a.connect("jaw" if kind=="act" else "fsm",kind,models.get("act"),camera,None)
        # ACT takes no diffusion noise, but uses the frozen predict() signature.
        a.noise = models["noise"]
    else:
        a.mode,a.model_bc,a.context = "goal",models["goal"],models["history"]
    a.row,a.log = {},[]
    a.tape = Record(a.t,a)
    return a


def save(a,track):
    t,tape = a.t,a.tape
    n = tape.steps
    states = [*tape.states,a.c.state]
    times = np.r_[np.arange(0,n,20),n]*t.m.opt.timestep
    q = np.array([*tape.qpos,t.d.qpos.copy()])
    vel = np.array([*tape.qvel,t.d.qvel[t.va]])
    b = t.d.body(a.rec["shape"])
    addr = t.m.jnt_qposadr[t.m.joint("block_free").id]
    sensors = tape.forces.copy()
    scores = [[x["both"],x["lift"],x["seated"],x["home"]] for x in tape.audit.rows]
    if n%20:
        sensors.append([*tape.last_force,tape.load])
        scores.append([False]*4)  # not eligible for a completed interval
    assert len(q)==len(times)==len(states)==len(sensors)+1==len(scores)+1
    assert len(tape.actions)==n
    others = [t.d.joint(name+"_free").qpos.copy() for name in ("glasses","can","brick")]
    path = h.OUT/(track+".npz")
    np.savez_compressed(path,q=q[:,t.qa],velocity=vel,commands=np.array(tape.actions).reshape(n,6),
                        cube=q[:,addr:addr+7],bin=np.r_[b.xpos,b.xquat],state=states,
                        time=times,others=others,sensor=np.array(sensors).reshape(-1,3),
                        audit=np.array(scores,bool).reshape(-1,4))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(a,layout,group,kind):
    seed = a.seed
    a.rec["shape"] = layout.shape
    a.preview_only = group=="3b"
    # Only the fixture factory is replaced. No geometry enters the controller.
    with patch.object(bins,"layout",return_value=layout.props(cam.scene.prop)):
        rec,tape = a.perform(home=True)
    clean = rec["end"]=="COMPLETE" and not (rec["unexpected"] or rec["drop"] or rec["collision"])
    result = tape.audit.result(clean)
    track = f"{group}_{seed}_{kind}"
    sha = save(a,track)
    states = {e["state"] for e in a.events}
    anchor = a.c.observation.get("anchor")
    xy = tape.start_xyz[:2]
    err = None if anchor is None else 1000*np.linalg.norm(anchor.item.position[:2]-xy)
    err3 = None if anchor is None else 1000*np.linalg.norm(anchor.item.position-tape.start_xyz)
    selected = int(err is not None and err<=10)
    reason = rec["reason"]
    plan = int("APPROACH" in states or rec.get("preview",0))
    attempted = "PLAN_APPROACH" in states
    ik = int(plan or (attempted and reason in ("approach_path","approach_rate",
                                                "approach_joint_limit","approach_initial_interference")))
    applied = sum(x=="GRASP" for x in tape.states)
    row = dict(group=group,seed=seed,policy=kind,track=track,sha256=sha,shape=layout.shape,
        cube_x=layout.cube[0],cube_y=layout.cube[1],cube_yaw=layout.cube[2],
        dest_x=layout.dest[0],dest_y=layout.dest[1],dest_yaw=layout.dest[2],draws=layout.attempts,
        stop=rec["end"],failure=rec["failure"],reason=reason,steps=tape.steps,
        selected=selected,detected=int(anchor is not None),xy_mm=err,xyz_mm=err3,
        ik=ik,plan=plan,issued=applied,gate=int(a.jaw is not None),
        preclose=getattr(a,"before_close",""),close_step=getattr(a,"close_index",None),
        peak_pad_n=tape.peak,prelift_push_mm=tape.push if applied else None,
        grip_drift_mm=tape.peak_slip,first=int(result["complete"] and not rec["retries"]),
        strict_complete=int(result["complete"] and rec["strict"]),fallback=0,
        history_sha=identity(a.context) if kind=="goal_history" else "",
        states="|".join(e["state"] for e in a.events),**result)
    for k in ("down","descended","hit","qualified","transfer","lower","opened","withdraw",
              "verified","physical","home","strict","wrong","unexpected","collision","drop",
              "recontact","recontacts","retries","extra_ik","v_peak","a_peak","duration","elapsed",
              "monitor_s","push_mm","slip_max","slip_mm","guard_ms","plan_planned","objects",
              "bin_view","initial_load","load","release_mm","placement_mm","result","lost",
              "x_est","y_est","axis_est","width_mm","fresh","plan_status","hit_types"):
        row[k] = rec.get(k)
    row.update(lift9j=rec["lift"],hold9j=rec["hold"])
    if group=="3b":
        assert tape.steps==0
    print(track,rec["end"],rec["failure"],reason,tape.steps,round(rec["elapsed"],2),flush=True)
    return row,[dict(track=track,**e) for e in a.events]


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.65*index)
    batch = sys.argv[1]
    models = dict(noise=torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE)))
    details = {}
    if batch!="positions":
        source, = Path("/kaggle/input").rglob("segments.csv")
        path = source.with_name("goal.npz")
        models.update(goal=dict(np.load(path)),history=train_context(source),act=read("act_100")[1])
        assert identity(models["history"])==CONTEXT
        details = dict(history=CONTEXT,goal=hashlib.sha256(path.read_bytes()).hexdigest(),
                       act=models["act"]["act"][2]["sha256"])
    rows,events = [],[]
    with rig() as args:
        t = args[0]
        if index==0:
            info = dict(batch=batch,python=platform.python_version(),mujoco=t.mj.__version__,
                        numpy=np.__version__,torch=torch.__version__,models=details,horizon=LIMIT,
                        timestep=t.m.opt.timestep,workers=3)
            (h.OUT/"runtime.json").write_text(json.dumps(info,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for group,seed in jobs(batch)[index::3]:
                layout = scene(group,seed,Path("pick.json"))
                for kind in POLICIES if group.startswith("p") else ("fsm",):
                    a = build(args,camera,models,seed,kind)
                    row,ev = measure(a,layout,group,kind)
                    rows.append(row)
                    events.extend(ev)
                    h.write(f"worker{index}.csv",rows)
    return rows,events


if __name__=="__main__":
    parallel(worker,("trials","events"))
    with ZipFile(h.OUT/"traces.zip","w") as z:
        for path in sorted(h.OUT.glob("*.npz")):
            z.write(path,path.name)
