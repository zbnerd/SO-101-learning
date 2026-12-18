"""Finite task permissions and an independent actuator veto. No simulation truth."""
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np

FLOW = """INITIALIZE OBSERVE SELECT_TARGET ESTIMATE_POSE PLAN_GRASP PLAN_APPROACH
APPROACH REOBSERVE DESCEND GRASP VERIFY_GRASP LIFT VERIFY_HOLD VERIFY_DESTINATION
PLAN_TRANSPORT TRANSPORT VERIFY_FREE_SPACE PLACE VERIFY_SUPPORT RELEASE RETRACT
VERIFY_PLACEMENT RETURN_HOME CHECK_REMAINING_TASKS COMPLETE""".split()
NEXT = dict(zip(FLOW, FLOW[1:]))
RETRIES = dict(OBSERVE=1, SELECT_TARGET=1, PLAN_APPROACH=1,
               VERIFY_DESTINATION=1, PLAN_TRANSPORT=1, VERIFY_FREE_SPACE=1,
               VERIFY_PLACEMENT=1)
MOVES = set("APPROACH DESCEND GRASP LIFT VERIFY_HOLD TRANSPORT PLACE RELEASE RETRACT VERIFY_PLACEMENT RETURN_HOME".split())
LIMIT = 60.  # seconds wall clock per state; sampled watchdog, not a preemptive timer
TTL = .20    # simulation seconds at consumption
TERMINAL = {"SAFE_STOP","COMPLETE"}


class Stop(Exception):
    pass


@dataclass
class Context:
    task: str
    state: str = ""
    previous: str = ""
    target: str = ""
    destination: str = ""
    epoch: int = 0
    observation: dict = field(default_factory=dict)
    stamp: float = -1.
    robot: tuple = ()
    grasp: str = "unknown"
    occupancy: str = "unknown"
    completed: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    retries: Counter = field(default_factory=Counter)
    reason: str = ""
    cancelled: bool = False
    last_path: str = ""

    def invalidate(self):
        self.epoch += 1
        self.last_path = ""


class Supervisor:
    """Only the approved stream may reach mj_step. A trip latches across all callbacks."""
    def __init__(self,lo,hi):
        self.lo,self.hi=lo,hi
        self.token=None
        self.latched=""
        self.count=0
        self.peaks=np.zeros(2)

    def veto(self,reason):
        self.latched=self.latched or reason
        raise Stop(self.latched)

    def path_clear(self,clear):
        if not clear:
            self.veto("blocked_exit")

    def check(self,c,clock,now):
        if self.latched or c.cancelled or c.state in TERMINAL:
            self.veto("cancel" if c.cancelled else "blocked")
        if now-clock>LIMIT:
            self.veto("state_timeout")

    def approve(self,c,path,linear,sim,robot):
        if self.latched or c.cancelled or c.state not in MOVES:
            self.veto("permission")
        if not 0<=sim-c.stamp<=TTL or not c.observation:
            self.veto("stale")
        q,v,u=robot[:3]
        if not all(np.array_equal(a,b) for a,b in zip(c.robot[:3],(q,v,u))):
            self.veto("changed_start")
        path=np.asarray(path)
        if (path.ndim!=2 or path.shape[1]!=6 or not len(path) or not np.isfinite(path).all()
                or (path<self.lo).any() or (path>self.hi).any()):
            self.veto("command_range")
        c.last_path=f"{c.task}/{c.epoch}/{c.state}/{self.count}"
        self.token=(c.task,c.target,c.destination,c.epoch,c.state,c.last_path)
        self.path=path.copy()
        self.linear=linear
        self.start=u.copy()
        self.index=0
        self.q,self.v=q.copy(),v.copy()
        self.time=sim

    def before(self,c,q,v,u,sim):
        if (self.latched or c.cancelled or c.state not in MOVES or
                self.token!=(c.task,c.target,c.destination,c.epoch,c.state,c.last_path)):
            self.veto("expired_path")
        if sim!=self.time or not np.array_equal(q,self.q) or not np.array_equal(v,self.v):
            self.veto("changed_state")
        i,j=divmod(self.index,20)
        if i>=len(self.path):
            self.veto("overrun")
        cmd=self.path[i]
        if self.linear:
            start=self.path[i-1] if i else self.start
            cmd=start+(cmd-start)*((j+1)/20)
        if not np.isfinite(u).all() or np.max(abs(cmd-u))>1.e-12:
            self.veto("sequence")
        self.index+=1
        self.count+=1

    def after(self,q,v,sim,dt):
        self.peaks=np.maximum(self.peaks,[max(abs(v)),max(abs(v-self.v))/dt])
        if not np.isfinite([q,v]).all() or abs(sim-self.time-dt)>1.e-9:
            self.veto("sensor_timeout")
        if (q<self.lo-.002).any() or (q>self.hi+.002).any():
            self.veto("joint_limit")
        if self.peaks[0]>8 or self.peaks[1]>5000:
            self.veto("motion_limit")
        self.q,self.v,self.time=q.copy(),v.copy(),sim


class Machine:
    def __init__(self,task,supervisor):
        self.c=Context(task)
        self.s=supervisor
        self.clock=perf_counter()
        self.events=[]
        self.resume=None
        self.failure=""
        self.enter("INITIALIZE",0.)

    def enter(self,state,sim,event="ok"):
        c=self.c
        now=perf_counter()
        prior=c.state
        if prior in TERMINAL:
            self.s.veto("terminal")
        if state!="SAFE_STOP":
            self.s.check(c,self.clock,now)
            legal=(not prior and state=="INITIALIZE" or NEXT.get(prior)==state
                   or (state=="RECOVERY" and prior in RETRIES and self.resume==prior)
                   or (prior=="RECOVERY" and state==self.resume)
                   or (prior=="VERIFY_PLACEMENT" and state=="COMPLETE" and event=="regression"))
            if not legal:
                self.s.veto("transition")
        self.events.append(dict(task=c.task,index=len(self.events),previous=prior,state=state,
                           event=event,sim_s=sim,wall_s=now-self.clock,commands=self.s.count,
                           retries=sum(c.retries.values()),epoch=c.epoch))
        c.previous,c.state=prior,state
        c.invalidate()
        self.clock=now

    def retry(self,reason,sim):
        c=self.c
        state=c.state
        if c.retries[state]>=RETRIES.get(state,0):
            raise Stop(reason)
        c.retries[state]+=1
        c.reason=reason
        self.resume=state
        self.enter("RECOVERY",sim,reason)
        self.enter(state,sim,"retry")
        self.resume=None

    def halt(self,reason,sim):
        self.failure=self.c.state
        self.c.failures.append((self.c.task,self.failure,reason))
        self.c.reason=reason
        self.s.latched=self.s.latched or reason
        self.enter("SAFE_STOP",sim,reason)
