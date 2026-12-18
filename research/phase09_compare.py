"""9n. Paired single-cube benchmark. Observations for scoring never enter predict()."""
import hashlib
import json
import sys
from time import perf_counter,sleep
import numpy as np
from phase09_fsm import parallel, rig, h
from phase09_fsm_task import Stream, Task, bins, arm
from phase09_place_audit import Sensors, relative_extents
from phase09_fsm_core import Supervisor, Stop, Context

LIMIT=900
SPLITS={"check":(2930000,4),"test":(2941000,30)}
KINDS=("bc","act","diffusion")


def stamp(t,shape):
    # Audit the initial state, including the otherwise static bin.
    scene=np.r_[t.d.qpos,t.d.qvel,t.d.ctrl,t.d.body(shape).xpos,t.d.body(shape).xquat]
    return hashlib.sha256(scene.astype("<f8").tobytes()).hexdigest()


def outcome(rows,clean):
    """Post-hoc, independent of the names of the controller's phases."""
    def run(key,n,begin=0):
        streak=0
        for i,r in enumerate(rows[begin:],begin):
            streak=streak+1 if r[key] else 0
            if streak>=n:
                return i
        return -1
    lift=run("lift",3)
    held=run("lift",60)
    stable=run("seated",60,held+1) if held>=0 else -1
    settled=bool(clean and stable>=0 and all(r["seated"] for r in rows[stable:]))
    reached=settled and len(rows)>=15 and all(r["home"] for r in rows[-15:])
    return dict(bilateral=int(any(r["both"] for r in rows)),lift=int(lift>=0),hold=int(held>=0),
                placed=int(settled),complete=int(reached),stable_frame=stable,
        max_rise_mm=max(0.,max((r["rise_mm"] for r in rows),default=0.)),
                closest_mm=min((r["distance_mm"] for r in rows),default=None))


class Audit:
    def __init__(self,t,shape):
        self.t=t
        self.shape=shape
        self.rows=[]
        self.start=t.d.body("block").xpos[2]
        self.digest=stamp(t,shape)
        self.idx=t.m.jnt_dofadr[t.m.joint("block_free").id]
        self.floor={t.m.geom(n).id for n in ("bin_floor","bin_0")}

    def sample(self):
        t=self.t
        m,d=t.m,t.d
        obj,b=d.body("block"),d.body(self.shape)
        pads=set()
        supported=False
        for pair in d.contact.geom:
            for a,g in (pair,pair[::-1]):
                if m.geom_bodyid[a]==m.body("block").id:
                    if g in t.pads:
                        pads.add(g)
                    if g in self.floor:
                        supported=True
        rise=obj.xpos[2]-self.start
        pts=relative_extents(obj.xpos,obj.xmat.reshape(3,3),b.xpos,b.xmat.reshape(3,3))
        xy=pts[:,:2]
        fits=(np.linalg.norm(xy,axis=1).max()<=.100 if self.shape=="round_bin"
              else (abs(xy)<=[.100,.087]).all())
        v=d.qvel[self.idx:self.idx+6]
        q=d.qpos[t.qa]
        self.rows.append(dict(both=len(pads)==2,lift=len(pads)==2 and rise>=.045 and not supported,
            seated=bool(fits and pts[:,2].min()>=.003 and pts[:,2].max()<=.048 and supported and
                        not pads and q[5]>=.47 and np.linalg.norm(v[:3])<.005 and np.linalg.norm(v[3:])<.1),
            home=bool(max(abs(q-h.HOME))<=.01 and max(abs(d.qvel[t.va]))<=.02),
            rise_mm=1000*rise,distance_mm=1000*np.linalg.norm(t.tcp()-obj.xpos)))

    def result(self,clean):
        return dict(initial=self.digest,frames=len(self.rows),**outcome(self.rows,clean))


class ScoredStream(Stream):
    """Read the same 30 Hz observation at the end of every complete interval."""
    audit=None

    def mj_step(self,m,d):
        if d is self.t.d:
            if self.steps>=20*LIMIT:
                raise Stop("horizon")
            assert self.audit is not None
        super().mj_step(m,d)
        if d is self.t.d and self.steps%20==0:
            self.audit.sample()


class ScoredTask(Task):
    def prepare(self):
        # Scene configured, first target command not yet written to ctrl.
        self.tape.audit=Audit(self.t,self.rec["shape"])
        return super().prepare()


def expert(inputs,seed):
    a=ScoredTask(*inputs,seed)
    a.tape=ScoredStream(a.t,a)
    rec,tape=a.perform(home=True)
    if tape.audit is None:
        tape.audit=Audit(a.t,rec["shape"])
    clean=rec["end"]=="COMPLETE" and not (rec["unexpected"] or rec["drop"] or rec["collision"])
    result=tape.audit.result(clean)
    return dict(seed=seed,shape=rec["shape"],policy="classical",mode="fsm",**result,
                commands=tape.steps,stop=rec["end"],reason=rec["reason"],sim_s=a.sim,
                elapsed=rec["elapsed"],physical=rec["physical"],strict=rec["strict"],home=rec["home"],
                retries=rec["retries"],guard_ms=rec.get("guard_ms"),monitor_s=rec["monitor_s"])


def classic_worker(index):
    first,n=SPLITS[sys.argv[2]]
    sleep(.75*index)
    rows=[]
    with rig() as inputs:
        for seed in range(first+index,first+n,3):
            row=expert(inputs,seed)
            rows.append(row)
            print(seed,row["reason"],row["complete"],row["strict"],flush=True)
    return (rows,)


if __name__=="__main__":
    if sys.argv[1]=="classic":
        parallel(classic_worker,("classic_"+sys.argv[2],))
    else:
        from phase09_transfer import worker
        parallel(worker,("frozen_"+sys.argv[2],"onset_"+sys.argv[2]))
