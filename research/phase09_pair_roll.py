"""Private CPU paired zero-shot study. Frozen weights, no optimizer or fallback."""
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import phase09_scale_roll as autonomous
from phase09_pair_probe import KINDS, full, legacy, policy
from phase09_payload_eval import pack
from phase09_payload_protocol import old, fingerprint
from phase09_place_audit import Tape, Sensors
from phase09_range import Classical, Record, h, measure, parallel, rig, save, identity
from phase09_stream_pinch import stream_rates, MAX_RATE

PROTO = json.loads(Path("protocol.json").read_text())


def candidates(job):
    if job=="dev":
        return PROTO["dev"],PROTO["controllers"]
    freeze=json.loads(Path("freeze.json").read_text())
    assert freeze["protocol"]==policy.digest(Path("protocol.json"))
    return freeze["jobs"][job],freeze["eligible"]


def models_for(labels,index):
    _,cal,*_=policy.replay.scene(False)
    assert policy.digest(Path("training.json"))==PROTO["sources"]
    loaded={}
    table={}
    for k in KINDS:
        for suffix,values in [("real4367",full(k,cal)),*legacy(k,cal)]:
            label=k+"_"+suffix
            loaded[label]={key:values[2][key] for key in ("sha256","resume") if key in values[2]}
            table[label]={k:values}
    if sys.argv[1]!="dev":
        assert loaded==json.loads(Path("weights.json").read_text())
    else:
        # Load all CPU states before any physical episode. Only checksums leave Kaggle.
        for k in KINDS:
            resume,=policy.INPUT.rglob("real4367_"+k+"_resume.pt")
            ck=torch.load(resume,map_location="cpu",weights_only=True)
            assert (ck["epoch"],ck["step"])==(1,9793)
            assert len(ck["rng"])==2 and ck["optimizer"]["state"] and ck["scaler"]
            assert all(torch.isfinite(v).all() for v in ck["model"].values())
            if k!="diffusion":
                assert ck["frames"]==2465943 and ck["episodes"]==4367
                assert ck["scheduler"]["last_epoch"]==9793
                prior=torch.load(resume.with_name(f"real4367_{k}_previous.pt"),
                                 map_location="cpu",weights_only=True)
                assert prior["spec"]==ck["spec"] and prior["step"]==ck["history"][-2]["step"]
                assert prior["cursor"]==288
        (h.OUT/f"loaded{index}.json").write_text(json.dumps(loaded,indent=2))
        print("Verified saved states before development",flush=True)
    return {name:table[name.rsplit("_",1)[0]] for name in labels if name!="fsm"}


def build(group,s):
    if group=="old":
        return old.layout("old",s,Path("pick.json"))
    with patch.dict(old.START,{group:s}):
        scene=old.layout(group,s)
    assert fingerprint(scene)==PROTO["scenes"][str(s)]
    return scene


class Hybrid(Classical):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage in ("lower","close"):
            self.boundaries[stage+"_prefix"]=identity(np.array(self.tape.actions))
            self.boundaries[stage+"_state"]=identity(np.concatenate(self.robot()[:3]))
        return super().grasp_segment(stage,goal,z,count,log)


def hybrid(args,camera,group,s,scene,label,weights,noise):
    k,scope=(label.split("_")[0],label.split("_")[-1])
    a=Hybrid(*args,s)
    a.connect(scope,k,weights,camera,noise)
    a.tape=Record(a.t,a)
    a.boundaries={}
    a.row,a.log={},[]
    row,events=measure(a,scene,group,label)
    row.update(scene=fingerprint(scene),delegated=int(bool(a.records)),
               learned=sum(r["applied"] for r in a.records),scope=scope,**a.boundaries)
    return row,events,[dict(track=row["track"],**r) for r in a.records]


class DirectTape(Tape):
    """Passive recording only. The 9n supervisor still owns all motor commands."""
    def mj_step(self,m,d):
        super().mj_step(m,d)
        if d is self.t.d:
            self.last_force,_,self.load=self.sensor.read(self.t)
            if self.steps%20==0:
                self.forces.append([*self.last_force,self.load])


class DirectGuard(autonomous.Supervisor):
    """Also enforce the same 30 Hz, three-command arm-rate limits used by the handoff."""
    def approve(self,c,path,linear,sim,robot):
        super().approve(c,path,linear,sim,robot)
        if not hasattr(self,"prev"):
            self.prev=np.tile(robot[2],(3,1))
        if (stream_rates(self.prev,np.asarray(path),False)>MAX_RATE).any():
            self.veto("direct_rate")
        self.prev=np.vstack((self.prev[1:],path[-1]))


def direct(t,camera,group,s,scene,label,weights):
    # The approach-to-lift and whole-policy arms are identical until lift.
    # No scripted handoff after a failed prefix. Never run the unguarded branch.
    assert group=="narrow" and s in range(3700000,3700006)
    k=label.split("_")[0]
    tape=DirectTape(t)
    tape.forces=[]
    tape.sensor=Sensors(t)
    def audit(t,shape):
        from phase09_compare import Audit
        tape.audit=Audit(t,shape)
        return tape.audit
    tic=perf_counter()
    with patch.object(t,"mj",tape),patch.object(autonomous,"Audit",audit), \
            patch.object(autonomous,"Supervisor",DirectGuard):
        rows,trace=autonomous.rollout(t,camera,s,k+"_4367",k,weights,True,900,guard_only=True)
    r,=rows
    steps=tape.steps
    assert steps==r["steps"] and r["mode"]=="guard"
    # If the final sensor sample latched an alarm, record the last completed interval.
    if len(tape.audit.rows)<steps//20:
        tape.audit.sample()
    assert len(tape.audit.rows)==steps//20
    tape.states=["DIRECT"]*((steps+19)//20)
    reason=r["stop"]
    track=f"{group}_{s}_{label}"
    agent=SimpleNamespace(t=t,tape=tape,c=SimpleNamespace(state="SAFE_STOP"),rec={"shape":scene.shape})
    digest=save(agent,track)
    metrics=tape.audit.result(False)
    row=dict(group=group,seed=s,policy=label,scope="direct",track=track,shape=scene.shape,sha256=digest,
             scene=fingerprint(scene),cube_x=scene.cube[0],cube_y=scene.cube[1],cube_yaw=scene.cube[2],
             dest_x=scene.dest[0],dest_y=scene.dest[1],dest_yaw=scene.dest[2],draws=scene.attempts,
             duration=t.d.time,elapsed=perf_counter()-tic,steps=steps,stop="SAFE_STOP",reason=reason,
             failure="DIRECT",delegated=1,learned=steps//20,strict=0,strict_complete=0,first=0,
             states="DIRECT|SAFE_STOP",collision=int("collision" in reason),peak_pad_n=r["peak_n"],
             guard_outcome=r["complete"],**metrics)
    if r["complete"] or r["hold"]:
        raise ValueError("Direct prefix reached hold. Requires a separate scored C/D study.")
    print(track,reason,steps,flush=True)
    return row,[],[dict(track=track,**v) for v in trace]


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.65*index)
    jobs,labels=candidates(sys.argv[1])
    table=models_for(labels,index)
    noise=torch.randn(900,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    trials,events,actions=[],[],[]
    with rig() as args:
        t=args[0]
        if not index:
            runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
                         mujoco=t.mj.__version__,dt=t.m.opt.timestep,job=sys.argv[1],
                         weights=PROTO["sources"],workers=3,controllers=labels)
            (h.OUT/"runtime.json").write_text(json.dumps(runtime,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for group,s in jobs[index::3]:
                scene=build(group,s)
                initial=None
                for label in labels:
                    if label.endswith("_direct"):
                        row,ev,steps=direct(t,camera,group,s,scene,label,table[label])
                    else:
                        row,ev,steps=hybrid(args,camera,group,s,scene,label,table.get(label),noise)
                    initial=initial or row["initial"]
                    assert row["initial"]==initial
                    trials.append(row)
                    events.extend(ev)
                    actions.extend(steps)
                h.write(f"progress{index}.csv",trials)
    return trials,events,actions


if __name__=="__main__":
    parallel(worker,("trials","events","decisions"))
    pack()
