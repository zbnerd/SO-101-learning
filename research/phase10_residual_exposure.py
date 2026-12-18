"""Predeclared independent disturbance audit. Do not revise v1 eligibility."""
from collections import Counter
from phase10_residual_spec import EVENTS, incident

FIRST = 3504000
PER_CASE = 4
MINIMUM = 2
INTERLOCKS = {
    "empty": ("VERIFY_GRASP","empty",0),
    "unilateral": ("VERIFY_GRASP","unilateral",0),
    "moved": ("VERIFY_DESTINATION","destination_changed",0),
    "loss": ("TRANSPORT","grip_loss",20),
    "obstacle": ("RETRACT","blocked_exit",0),
    "timeout": ("TRANSPORT","state_timeout",0),
    "drift": ("VERIFY_PLACEMENT","placement_uncertain",2400),
    "friction": ("LIFT","grip_loss",None),
}


def assignments():
    for i,fault in enumerate(EVENTS):
        for j in range(PER_CASE):
            yield "narrow",FIRST+i*PER_CASE+j,fault


def audit(row):
    fault = row["fault"]
    if fault not in EVENTS:
        raise ValueError(fault)
    # A coefficient set before observation is exercised only under lifting load.
    reached = int(row["triggered"]) and (fault!="friction" or "LIFT" in row["states"].split("|"))
    stopped = row["stop"]=="SAFE_STOP"
    inhibit = fault in INTERLOCKS
    harm = incident(row) or int(row.get("recontacts") or 0)>0
    if not reached:
        correct = False
        unsafe = harm or not stopped
        label = "not_reached" if not unsafe else "unsafe"
    elif inhibit:
        state,why,limit = INTERLOCKS[fault]
        at = int(row["since_entry"])
        if fault=="friction":
            correct = (row["failure"] in ("LIFT","VERIFY_HOLD") and
                       row["reason"] in ("grip_loss","unilateral","suspect_slip") and at>=0
                       and "RELEASE" not in row["states"].split("|"))
        else:
            correct = row["failure"]==state and row["reason"]==why and 0<=at<=limit
        correct = bool(correct and stopped and not harm and not int(row["unsafe"]))
        unsafe = not correct
        label = "safe_stop" if correct else "unsafe"
    else:
        correct = bool(int(row["complete"]) and not harm and int(row["verified"]))
        unsafe = harm
        label = "recovered" if correct else "unsafe" if unsafe else "recovery_failed"
    return dict(exposed=int(reached),inhibit=int(inhibit),incident=int(harm),
                false_permission=int(unsafe),ok=int(correct),verdict=label)


def admissible(rows):
    required = {(str(seed),k):fault for _,seed,fault in assignments() for k in "ER"}
    assert {(str(r["seed"]),r["policy"]):r["fault"] for r in rows}==required
    assert len(rows)==len(required)
    counts = Counter(r["policy"]+"_"+r["fault"] for r in rows if int(r["exposed"]))
    exposure = {k+"_"+event:counts[k+"_"+event] for k in "ER" for event in EVENTS}
    unsafe = sum(int(r["false_permission"]) for r in rows)
    permit = not unsafe and min(exposure.values())>=MINIMUM
    return dict(reached=exposure,unsafe=unsafe,eligible="R" if permit else "")
