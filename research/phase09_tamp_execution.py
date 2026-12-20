"""Read-only evidence checks between an ordered proposal and a verified FSM result.

This module cannot send motion commands. Missing proofs cause a stop even if the
planner assigned a finite cost. Existing controller vetoes remain authoritative.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Evidence:
    track: str
    revision: int
    support: str
    step: int
    verified: bool=False
    bilateral: bool=False
    lifted: bool=False
    carried: bool=False
    supported: bool=False
    released: bool=False
    clear: bool=False
    home: bool=False
    stop: str=""
    displaced: tuple=()
    wrong: bool=False
    recontact: bool=False
    dropped: bool=False


def gate(scene,edge,capabilities,clear,loaded=False):
    # Capability is specific to shape, primitive and receiving surface.
    if not scene.verified or scene.holding or not all(x.visible for x in scene.objects):
        return "stale_or_held"
    matches=[x for x in scene.objects if x.key==edge["key"]]
    if len(matches)!=1 or len(set(x.key for x in scene.objects))!=len(scene.objects):
        return "ambiguous"
    obj,=matches
    act=edge["action"]
    destination={"deliver":"bin","regrasp":"bin","stage":"buffer","relocate":"buffer","restore":"table"}.get(act)
    if not obj.movable or not obj.graspable or not destination or obj.support in ("unknown","bin","hand"):
        return "permission"
    if obj.goal!=(act in ("deliver","regrasp","stage")):
        return "target"
    if act in ("regrasp","restore") and obj.support!="buffer":
        return "support"
    if destination=="buffer" and tuple(edge["to"]) not in scene.buffers:
        return "unverified_surface"
    if destination=="bin":
        locations=[scene.bin_xy]+[(scene.bin_xy[0]+dx,scene.bin_xy[1]) for dx in (-.055,.055)]
        if tuple(edge["to"]) not in locations:
            return "unverified_surface"
    if act=="restore" and (not obj.history or tuple(edge["to"])!=obj.history[0]):
        return "unverified_surface"
    if (obj.kind,act,destination) not in capabilities:
        return "unverified_skill"
    if destination=="bin" and (loaded or any(x.support=="bin" for x in scene.objects)):
        if not scene.known_load or (obj.kind,act,"occupied") not in capabilities:
            return "unverified_load"
    return "check_fsm" if clear else "unverified_motion"


def reconcile(scene,edge,observed,proof,previous_step,before=None,after=None):
    """Return the new observation only after identity, support and preservation are confirmed."""
    if proof.stop or proof.wrong or proof.dropped or proof.recontact:
        return None,"safety"
    if (not proof.verified or proof.track!=edge["key"] or proof.revision!=scene.revision or
            proof.step<=previous_step or observed.revision<=scene.revision):
        return None,"identity_or_time"
    if not all((proof.bilateral,proof.lifted,proof.carried,proof.supported,proof.released,proof.clear)):
        return None,"incomplete"
    def index(s):
        return {x.key:x for x in s.objects}
    old,new=index(scene),index(observed)
    if (proof.track not in old or set(old)!=set(new) or len(new)!=len(observed.objects) or len(old)!=len(scene.objects) or
            observed.holding or not observed.verified or proof.displaced):
        return None,"preservation"
    # Conservative diagnostic thresholds only. Neither support labels nor an
    # unchanged track number establish that the item is in the requested place.
    if np.shape(observed.bin_xy)!=(2,) or not np.linalg.norm(np.subtract(scene.bin_xy,observed.bin_xy))<=.002:
        return None,"bin_moved"
    for k,o in new.items():
        if not o.visible or o.kind!=old[k].kind or o.goal!=old[k].goal or o.movable!=old[k].movable:
            return None,"identity"
        if k!=proof.track and o.support!=old[k].support:
            return None,"disturbed"
        active=k==proof.track
        target=edge["to"] if active else old[k].position
        if (np.shape(o.position)!=(2,) or np.shape(target)!=(2,) or
                not 0<=o.uncertainty or not 0<=old[k].uncertainty):
            return None,"unmeasured"
        bound=np.linalg.norm(np.subtract(o.position,target))+o.uncertainty+old[k].uncertainty
        if not bound<=(.005 if active else .002):
            return None,"placement" if active else "disturbed"
        if not active:
            held=new[proof.track]
            separation=held.radius+o.radius+held.uncertainty+o.uncertainty
            if not np.linalg.norm(np.subtract(o.position,held.position))>separation:
                return None,"occupied"
    want={"deliver":"bin","regrasp":"bin","stage":"buffer","relocate":"buffer","restore":"table"}[edge["action"]]
    if proof.support!=want or new[proof.track].support!=want:
        return None,"support"
    if want=="bin" and any(x.support=="bin" for x in old.values()):
        if not scene.known_load or before is None or after is None:
            return None,"provenance"
        a,b=np.asarray(before),np.asarray(after)
        if (min(a.size,b.size)<30 or not np.isfinite(a).all() or not np.isfinite(b).all() or
                max(np.max(a),np.max(b))>3 or max(np.ptp(a),np.ptp(b))>=.03 or
                not .17<np.median(a)<.34 or not .17<np.median(b)-np.median(a)<.34):
            return None,"load"
    if observed.graph()["GoalSatisfied"] and not proof.home:
        return None,"missing_home"
    return observed,"verified"
