"""One high-level decision at OBSERVE, with real 600 Hz servo and independent safety checks."""
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch

import gymnasium as gym
import numpy as np

import phase09_sight_protocol as protocol
from phase09_payload_protocol import layout as archived, fingerprint
from phase09_payload_task import Task, view
from phase09_range import rig, Audit, cam, bins, Stop, fb
from phase09_sight_task import motion

GROUPS = ("narrow","cube","bin","both")
ACTIONS = ("top","minus_turn","plus_turn","fusion","minus_camera","plus_camera","stop")
VETO = {"conflict","occupied","ambiguous","disagreement","occupied_ray"}
DIM = 6+6+3+4+2+6+3


def fixture(group, seed):
    if 3400000 <= seed < 3420000:
        with patch.dict(protocol.START, {group:seed}):
            return protocol.layout(group,seed)
    return archived(group, seed)


def observation(robot, packet, status):
    q,v,_,tcp,quat = robot
    pts,hidden = view.points(packet)
    features = []
    for lo,hi in ((.043,.055),(.024,.032)):
        p = pts[(pts[:,2]>lo)&(pts[:,2]<hi)]
        features.extend([len(p)/1000,*(p[:,:2].mean(0)*4 if len(p) else (0.,0.))])
    # The seed, renderer IDs and reference positions are never policy inputs.
    x = np.r_[q,v,tcp,quat,status=="clear",hidden/49152,features,
              status=="occluded",status=="uncertain",status in VETO]
    assert x.size == DIM and np.isfinite(x).all()
    return x.astype("f")


def mask(x):
    allow = np.ones(len(ACTIONS),bool)
    if x[-1]:
        allow[:-1] = False
    if x[19]:
        allow[1:3] = False
    return allow


def choose_view(a, packet, status, action):
    """Attempt one guarded action. Extra cameras must agree before a change of view."""
    if status in VETO or action==6:
        raise Stop("bin_"+status if status in VETO else "abstain")
    if action in (1,2):
        a.observed(frame=0)
        motion.turn(a, (-1.4,1.4)[action-1],packet)
    frame = 11 if a.looks else 1
    top = view.observe(a.t,a.r,a.seed,frame)
    if action == 0:
        return top, "top"
    keys = view.SETS["TSS"]
    packets = view.acquire(a.t,a.r,a.seed,frame,keys,top)
    result, info = a.combine(packets,keys)
    if result is None:
        raise Stop("bin_"+info["why"])
    selected = info["selected"]
    if action in (4,5):
        requested = ("minus","plus")[action-4]
        if packets[requested][1][1]=="clear":
            selected = requested
    return (packets[selected][0],result[1]), selected


def check_target(a,b,key,plan=False):
    if b is None or b.status!="clear":
        raise Stop("bin_unclear")
    ctx = view.shift(a.t,view.CAMERAS[key]) if key!="top" else nullcontext()
    with ctx:
        obs,items,why = cam.servo.initial(a.t,a.r,a.model,a.seed,"block")
        if obs is None and why=="scene":
            obs,items,why = a.guard.review(a.t,a.r,a.model,a.seed,b,items)
        if obs is None or len(items)!=2 or not any(o.class_name==b.name for o in items):
            raise Stop("target_"+why)
        if plan:
            start = perf_counter()
            candidates = cam.geo.proposals(obs)
            a.candidate_s = perf_counter()-start
            start = perf_counter()
            path,_,why = cam.route(a.p,fb.Robot.read(a.t),items,candidates)
            a.plan_s = perf_counter()-start
            if path is None:
                raise Stop("approach_"+why)
        return obs.item.position.copy()


class ObserveEnv(gym.Env):
    """Contextual bandit. A step is one re-observation option, never a pick-and-place score."""
    metadata = {"render_modes":[]}

    def __init__(self, group=None, plan=False):
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-100.,100.,(DIM,),dtype=np.float32)
        self.group,self.plan = group,plan
        self.session = None
        self.active = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.session is None:
            self.session = rig()
            self.args = self.session.__enter__()
        start = perf_counter()
        s = int(seed if seed is not None and 3400000<=seed<3410000 else
                self.np_random.integers(3408000,3409000))
        group = self.group or GROUPS[(s//2)%4]
        self.scene = scene = fixture(group,s)
        self.agent = a = Task(self.args,s,"D",{},None)
        t = a.t
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop))
        a.tape.audit = Audit(t,scene.shape)
        a.go("OBSERVE")
        tic = perf_counter()
        self.packet,(_,self.status) = view.observe(t,a.r,s,0)
        self.render_s = perf_counter()-tic
        self.x = observation(a.robot(),self.packet,self.status)
        self.active = True
        self.reset_s = perf_counter()-start
        return self.x.copy(),{"mask":mask(self.x)}

    def step(self, action):
        if not self.active or not self.action_space.contains(action):
            raise ValueError("reset required or invalid action")
        self.active = False
        a = self.agent
        t = a.t
        t.mj = a.tape
        reason,ok,found = "ok",False,False
        x = self.x.copy()
        try:
            if not mask(self.x)[action]:
                raise Stop("masked")
            (packet,(b,status)),key = choose_view(a,self.packet,self.status,int(action))
            x = observation(a.robot(),packet,status)
            if status!="clear":
                raise Stop("bin_"+status)
            found = True
            estimate = check_target(a,b,key,self.plan)
            # Scoring only. This result never changes the observation or the command.
            ok = bool(np.linalg.norm(estimate[:2]-self.scene.cube[:2])<=.01 and
                      np.linalg.norm(b.center-self.scene.dest[:2])<=.01 and b.name==self.scene.shape)
            if not ok:
                reason = "mismatch"
        except Stop as exc:
            reason = str(exc)
            a.halt(reason,a.sim)
        finally:
            t.mj = a.tape.api
        self.n = a.tape.steps
        hazard = reason in ("collision","look_contact","mismatch")
        reward = -100. if hazard else 10.-2.*min(self.n/1800,1.) if ok else -2.
        return x,float(reward),True,False,dict(success=ok,found=found,steps=self.n,
                                                reason=reason,hazard=hazard)

    def close(self):
        if self.session:
            self.session.__exit__(None,None,None)
            self.session = None
        self.active = False
