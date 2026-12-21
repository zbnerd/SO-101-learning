"""Phase 9y. Run either non-dispatching diagnostics or closed loops in an offline CPU notebook."""
from pathlib import Path
import json
import sys
from unittest.mock import patch
import torch

import phase09_pitch_roll as runner
import phase09_pitch_xroll as old
from phase09_pitch_roll import (ledger, run, Adaptive, parallel, rig, pack, h, JOB, DATA)
from phase09_pitch_xcontrol import Fusion
from phase09_pitch_ycontrol import Observer


class Baseline(Fusion):
    def configure(self, key):
        assert key == "B"
        super().configure("J")


def diagnostics(i, args):
    # These two modules and their teacher labels are absent from the rollout bundle.
    from phase09_pitch_ycapture import Capture
    import phase09_pitch_yblind as blind
    import phase09_pitch_ydetect as detection
    results = [[] for _ in range(5)]
    for j, case in enumerate((*old.negative.NEG, "thin", "touch", "missing_target", "missing_bin")):
        if j % 3 == i:
            with patch.object(old, "Fusion", Observer):
                for key in DATA["candidates"]:
                    results[4].append(old.dry(args, case, 4135000+j, key))
    for item in DATA["blind"][i::3]:
        results[0].extend(blind.probe(args, item))
        print("BLIND", item["seed"], len(results[0]), flush=True)
    for item in DATA["detect"][i::3]:
        with Capture().listen(args[0]) as capture:
            observations = detection.probe(args, item, capture)
        for table, rows in zip(results[1:4], observations, strict=True):
            table.extend(rows)
        print("DETECT", item["seed"], len(results[1]), flush=True)
    return results


def worker(i):
    torch.set_num_threads(1)
    diagnostic = JOB == "y-probe"
    ledger.ROOT = h.OUT/"probes" if diagnostic else Path("/kaggle/temp/episodes")
    groups = [[] for _ in range(10)]
    with rig() as args:
        if i == 0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB, mujoco=args[0].mj.__version__,
                python=sys.version, allocation=ledger.filehash(Path("allocation.json")), dispatch=not diagnostic,
                model=ledger.policy.DEPTH_SHA, hz=600, deadline=30, workers=3)))
        if diagnostic:
            return diagnostics(i, args)
        for item in DATA["jobs"][JOB][i::3]:
            initial = None
            for key in DATA["labels"]:
                assert DATA["eligibility"][key]["pass"]
                owner = []
                def create(*params):
                    controller = {"A": Adaptive, "B": Baseline}.get(key, Observer)
                    owner.append(controller(*params))
                    return owner[0]
                with patch.object(runner, "Adaptive", create):
                    trial = run(args, item, key)
                row = trial[0][0]
                initial = initial or row["initial"]
                assert row["initial"] == initial
                for dest, rows in zip(groups[:8], trial, strict=True):
                    dest.extend(rows)
                for dest, field in zip(groups[8:], ("checklog", "decisions")):
                    dest.extend(dict(track=row["track"], **e) for e in getattr(owner[0], field, []))
                h.write(f"progress{i}.csv", groups[0])
    return groups


if __name__ == "__main__":
    if JOB == "y-probe":
        parallel(worker, ("blind", "detect", "tracking", "oracle", "safety"))
    else:
        parallel(worker, ("trials", "events", "angles", "views", "looks", "choices", "poses", "receipts",
                          "stages", "requests"))
        pack()
