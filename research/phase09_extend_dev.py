"""9r-f physical development. No Test or historical scenes, no optimization."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import phase09_adapt_roll as roll
from phase09_extend_verify import load_gpu, verify_gpu, screen, CANDIDATES, DEV

SHA = Path(__file__).with_name("extend_gpu.sha256").read_text().strip()


def variants(job):
    for name, weights in load_gpu(CANDIDATES,SHA).items():
        yield name+"_jaw","diffusion",weights


def run(index):
    with patch.object(roll,"candidates",variants):
        return roll.worker(index,DEV)


if __name__ == "__main__":
    card, = roll.policy.INPUT.rglob("extend_gpu.json")
    plan = json.loads(Path(__file__).with_name("extend_plan.json").read_text())
    lookup = verify_gpu(json.loads(card.read_text()),plan)
    weights = load_gpu(lookup,SHA,plan)
    print("Verified 18 model files and inputs",flush=True)
    del weights
    roll.parallel(run,("extend_trials","extend_events","extend_steps"))
    path = roll.h.OUT/"extend_trials.csv"
    with path.open() as f:
        frozen = screen(list(csv.DictReader(f)))
    frozen.update(card=SHA,weights={k:r["sha256"] for k,r in lookup.items()},
                  trials=sha256(path.read_bytes()).hexdigest())
    roll.pack()
    (roll.h.OUT/"extend_freeze.json").write_text(json.dumps(frozen,indent=2))
