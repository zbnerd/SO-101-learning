"""CPU only. Reuse the read-only 40-model card after the six-scene safety screen."""
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import phase09_adapt_dose as dev
from phase09_adapt_dose import roll, scope


def plan():
    return json.loads(Path(__file__).with_name("grid_freeze.json").read_text())


def run(i):
    frozen = plan()
    seeds = frozen["batches"][sys.argv[2]]
    controls = partial(dev.controls, eligible=frozen["eligible"])
    with patch.object(roll, "candidates", controls), patch.object(roll, "Task", dev.ScopedTask):
        return roll.worker(i, seeds)


if __name__ == "__main__":
    assert len(sys.argv)==3 and sys.argv[1]=="dose"
    doc = dev.verify_inputs()
    frozen = plan()
    assert frozen["card"] == dev.GPU_CARD
    assert sorted(s for batch in frozen["batches"].values() for s in batch) == list(range(3304000,3304030))
    assert frozen["eligible"] == [r["name"]+"_"+role for r,role in scope(doc)
                                  if frozen["results"][r["name"]+"_"+role]["accepted"]]
    assert frozen["eligible"] and sys.argv[2] in frozen["batches"]
    roll.parallel(run, ("dose_trials","dose_events","dose_steps"))
    roll.pack()
