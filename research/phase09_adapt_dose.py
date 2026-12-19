"""9r-d/e. CPU evaluation, after inspecting a user-saved GPU output version."""
import json
import sys
from unittest.mock import patch

import phase09_adapt_roll as roll
from phase09_adapt_eligibility import scope

GPU_CARD = "e88d326235283f0b4a1488ea71bf314770cd72d9804156c7cb3a18caea41cc9f"


class ScopedTask(roll.Task):
    """Retain the original stream preview, safety checks and post-grasp gate."""

    def connect(self, start, kind, weights, renderer, noise):
        if start=="fsm":
            return super().connect(start,kind,weights,renderer,noise)
        role,params = weights
        assert start=="jaw" and role in ("jaw","close","lower_only","both")
        self.scope = role
        return super().connect("lower" if role in ("lower_only","both") else role,
                               kind,params,renderer,noise)

    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close" or getattr(self,"scope",None)!="lower_only":
            return super().grasp_segment(stage,goal,z,count,log)
        # The normal jaw planner now checks its path from the actual end of descent.
        with patch.object(self,"start","fsm"):
            return super().grasp_segment(stage,goal,z,count,log)


def controls(job, eligible=None):
    assert job=="dose"
    card, = roll.policy.INPUT.rglob("adapt_gpu.json")
    assert roll.policy.digest(card) == GPU_CARD
    doc = json.loads(card.read_text())
    for r,role in scope(doc):
        name,k = r["name"],r["kind"]
        if eligible is not None and name+"_"+role not in eligible:
            continue
        weights = roll.restore(k,card.with_name(name+".pt"),r["sha256"],r["split"])
        yield name+"_"+role,k,(role,weights)


def run(i):
    with patch.object(roll,"candidates",controls),patch.object(roll,"Task",ScopedTask):
        return roll.worker(i)


def verify_inputs():
    card, = roll.policy.INPUT.rglob("adapt_gpu.json")
    assert roll.policy.digest(card) == GPU_CARD
    doc = json.loads(card.read_text())
    assert len(scope(doc)) == 22
    weights = {r["name"]:roll.policy.digest(card.with_name(r["name"]+".pt")) for r in doc["runs"]}
    assert weights == {r["name"]:r["sha256"] for r in doc["runs"]}
    (roll.h.OUT/"dose_input.json").write_text(json.dumps(dict(
        card=GPU_CARD, source="geekdele/so101-phase09-adapt-progress/2", weights=weights,
        torch=str(roll.torch.__version__), python=sys.version), indent=2))
    print("Verified all 40 checkpoint hashes", flush=True)
    return doc


if __name__=="__main__":
    assert sys.argv[1:]==["dose"]
    verify_inputs()
    roll.parallel(run,("dose_trials","dose_events","dose_steps"))
    roll.pack()
