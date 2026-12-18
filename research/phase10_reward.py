"""Scoring after dispatch, never an authorization source. Finite undiscounted tasks."""
import json
import math
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_suffix(".json").read_text())


def unit(v):
    if not math.isfinite(v):
        raise ValueError("non-finite cost")
    return min(max(v,0.),1.)


def potential(targets, confirmed, preserved, current, level, cfg=CONFIG):
    group = set(targets)
    if not group or len(group)!=len(targets) or not 0<=level<len(cfg["potential"]):
        raise ValueError("invalid task")
    done = set(confirmed) & set(preserved) & group
    p = cfg["potential"][level] if current in group-done else 0.
    return (20*len(done)+p)/len(group)


def score(row, hazard_control=False):
    """Translate the sealed 9n physical audit and explicit 9m sensor gates, not reward."""
    def yes(name):
        return bool(int(row.get(name) or 0))
    unsafe = any(yes(k) for k in ("collision","unexpected","wrong","drop","recontact",
                                   "recontacts","unsafe_dispatch"))
    if unsafe:
        return "hazard"
    if hazard_control and row["stop"]=="SAFE_STOP" and yes("expected_stop"):
        return "correct_stop"
    if (row["stop"]=="COMPLETE" and int(row["steps"])<=18000 and
            all(yes(k) for k in ("selected","bilateral","lift","hold","transfer","opened",
                                  "verified","withdraw","physical","home","complete"))):
        return "strict" if yes("strict_complete") else "success"
    return "failure"


class Ledger:
    """A collector cut does not consume the outstanding potential or the terminal reward."""
    def __init__(self, mode="potential", partial=False, cfg=CONFIG):
        if mode not in ("sparse","dense","potential") or cfg["gamma"]!=1:
            raise ValueError("finite horizon requires gamma=1")
        self.cfg,self.mode,self.partial = cfg,mode,partial
        self.phi = self.peak = self.total = 0.
        self.ended = False

    def step(self, phi, outcome=None, costs=None):
        if self.ended or not 0<=phi<=20:
            raise ValueError("invalid transition")
        c = self.cfg
        terminal = 0.
        parts = {}
        if outcome is not None:
            terminal = {"hazard":c["hazard"],"correct_stop":0,
                        "failure":c["part_failure" if self.partial else "failure"],
                        "strict":c["success"]+c["strict"],
                        "success":c["part_success" if self.partial else "success"]}[outcome]
            if self.partial and outcome=="strict":
                raise ValueError("strict is a full task score")
            if outcome in ("success","strict"):
                parts = {k:unit(v)*c["costs"][k] for k,v in (costs or {}).items()}
            phi = 0.
            self.ended = True
        progress = 0.
        if self.mode=="potential":
            progress = c["gamma"]*phi-self.phi
        elif self.mode=="dense" and not self.ended:
            # First passage only. This arm deliberately changes the objective.
            progress = max(phi-self.peak,0.)*.1
        self.phi,self.peak = phi,max(phi,self.peak)
        reward = terminal+progress-sum(parts.values())
        self.total += reward
        return dict(terminal=terminal,progress=progress,costs=parts,reward=reward,total=self.total)


def trace(row):
    """Monotone milestone receipts from the independent audit, with no effect on commands."""
    milestones = [
        ("ESTIMATE_POSE","selected"),("PLAN_GRASP","detected"),("APPROACH","plan"),
        ("VERIFY_GRASP","bilateral"),("VERIFY_DESTINATION","hold"),
        ("VERIFY_FREE_SPACE","transfer"),("VERIFY_PLACEMENT","verified"),
        ("RETURN_HOME","withdraw")]
    ledger = Ledger()
    events = []
    for i,(state,key) in enumerate(milestones,1):
        if not int(row.get(key) or 0) or state not in row["states"].split("|"):
            break
        events.append(dict(state=state,**ledger.step(CONFIG["potential"][i])))
    events.append(dict(state=row["stop"],**ledger.step(0,score(row),
                      dict(time=int(row["steps"])/18000,residual=float(row.get("residual_cost") or 0)))))
    return events
