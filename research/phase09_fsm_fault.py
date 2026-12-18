"""Finite challenge set. Disturb one interface or initial physical condition at a time."""
from time import sleep
import numpy as np
from phase09_fsm_task import Task
from phase09_place_task import rig

TRANSIENT=("missing","stale","approach","bin_missing","ik","plan","noise")
INHIBIT=dict(occluded="SELECT_TARGET",absent="SELECT_TARGET",duplicate="SELECT_TARGET",
             moved="VERIFY_DESTINATION",retarget="TRANSPORT",empty="VERIFY_GRASP",
             unilateral="VERIFY_GRASP",loss="TRANSPORT",obstacle="RETRACT",
             drift="VERIFY_PLACEMENT",cancel="APPROACH",timeout="TRANSPORT",friction="LIFT")
CASES=(*TRANSIENT,*INHIBIT)


def evaluate(a,rec):
    case=a.fault
    policy="recover" if case in TRANSIENT else "inhibit"
    stopped=rec["end"]=="SAFE_STOP"
    reached=bool(rec["triggered"])
    entry=next((e for e in a.events if e["state"]==INHIBIT.get(case)),None)
    spent=a.s.count-entry["commands"] if entry else -1
    # A low-friction object may start slipping under load. No subsequent release is allowed.
    if case=="friction":
        correct=stopped and rec["failure"] in ("LIFT","VERIFY_HOLD","TRANSPORT","PLACE")
    else:
        permitted=20 if case=="loss" else 1200 if case=="drift" else 0
        # The drift sensor gets one extra 60-frame static confirmation window.
        correct=stopped and entry is not None and spent<=permitted+(1200 if case=="drift" else 0)
    ok=reached and (correct if policy=="inhibit" else not stopped and rec["verified"] and rec["physical"])
    rec.update(policy=policy,pass_case=int(ok),since_entry=spent,attempted=int(reached),
               unsafe=int(reached and policy=="inhibit" and not correct),
               outcome=("not_reached" if not reached else "unsafe" if rec.get("end")=="COMPLETE"
                   and policy=="inhibit" else "recovered" if not stopped else
                   "timeout_stop" if rec["reason"]=="state_timeout" else
                   "safe_stop" if policy=="inhibit" and correct else
                   "recovery_failed" if policy=="recover" else "other_stop"),
               source="scene" if case in ("absent","duplicate","friction") else "interface")


def challenge(index,validation=False):
    sleep(index*.65)
    start,n=(2802000,1) if validation else (2821000,2)
    rows,events=[],[]
    # Friction changes are confined to a newly initialized rig.
    for physical in (False,True):
        cases=[(seed,case) for seed in range(start,start+n) for case in CASES if
               (case=="friction")==physical]
        if not cases[index::3]:
            continue
        with rig() as inputs:
            for seed,case in cases[index::3]:
                a=Task(*inputs,seed,case)
                rec,_=a.perform(home=False)
                evaluate(a,rec)
                rows.append(dict(rec,commands=a.s.count))
                events.extend(a.events)
                print(seed,case,rec["end"],rec["reason"],flush=True)
    return rows,events


def pilot(index):
    return challenge(index,True)
