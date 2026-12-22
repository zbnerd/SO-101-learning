"""10.2. Paired live rollouts on the private, offline 9y CPU rig."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import phase09_pitch_roll as run
import phase09_pitch_xroll as checks
from phase09_pitch_ycontrol import Observer, bins
from phase09_pitch_roll import DATA, JOB, Adaptive, ledger, h, rig, parallel, pack
from phase10_loop_sensor import frozen, predict, destination, SIZE, THRESHOLD

NAMES = ("trials", "events", "angles", "views", "looks", "choices", "poses", "receipts",
         "stages", "requests", "observations", "adoptions", "safety")


class Plain(Adaptive):
    def configure(self, key):
        assert key in ("A", "C")
        super().configure("A")


class Integrated(Observer):
    def configure(self, key):
        assert key in ("B", "D")
        super().configure("G")


class Trace:
    def __init__(self, key, net):
        self.agent = None
        self.net = net if key in ("C", "D") else None
        self.controller = Plain if key in ("A", "C") else Integrated
        self.samples = []
        self.adoptions = []
        self.origin = perf_counter()
        self.fit = bins.destination

    def create(self, *args):
        self.agent = self.controller(*args)
        original = self.agent.observed

        def observed(**values):
            original(**values)
            b = values.get("bin")
            if b is not None:
                self.adoptions.append(dict(state=self.agent.c.state, sim_s=self.agent.sim,
                    reflected_ms=(perf_counter()-self.origin)*1000, through=self.samples[-1][0]["packet"],
                    source="whole_depth" if self.net is not None else "depth", **bins.fields(b, b.status)))
        self.agent.observed = observed
        return self.agent

    def sense(self, packet, width=.032):
        a = self.agent
        tape = a.tape
        i = len(tape.packets)-1
        step, frame, depth_ms, _, readings = tape.packets[i]
        assert np.array_equal(packet[0]["top"][0], readings["top"][0], equal_nan=True)
        sim = a.sim
        tic = perf_counter()
        mask = None
        info = {}
        if self.net is None:
            b, status = self.fit(packet, width)
            guard = proposal = status
        else:
            # Render at precisely the same instant and extrinsics as this depth packet.
            a.r.update_scene(a.t.d, camera="top", scene_option=a.t.opts)
            rgb = a.r.render().copy()
            rgb_ms = (perf_counter()-tic)*1000
            mask, info = predict(self.net, rgb)
            info.update(rgb_ms=rgb_ms, done_ms=(perf_counter()-self.origin)*1000)
            tape.frames_rgb.append((i, rgb))
            b, status, guard, proposal = destination(bins, self.fit, packet, mask, info["detections"], width)
        end = perf_counter()
        assert sim == a.sim and step == tape.steps
        sample = dict(packet=i, frame=frame, step=step, sim_s=sim, state=a.c.state, depth_ms=depth_ms,
                      camera_y=readings["top"][2][1], capture_ms=(tic-self.origin)*1000,
                      returned_ms=(end-self.origin)*1000, total_ms=(end-tic)*1000+depth_ms,
                      source="whole_depth" if self.net is not None else "depth",
                      veto_probe=guard, proposal=proposal, **info, **bins.fields(b, status))
        self.samples.append((sample, mask))
        if mask is not None:
            src = tape.db.arrays("sensor", f"destination{i}", mask=mask)
            tape.db.event("observation", channel="sensor", path=src, weight=DATA["weight"], **sample)
        return b, status

    @contextmanager
    def active(self):
        with patch.object(run, "Adaptive", self.create), patch.object(checks, "Fusion", self.create), \
                patch.object(bins, "destination", self.sense):
            yield


def score(trace, row):
    # Called only after the closed loop and the separate 9u truth capture have ended.
    out = []
    for d, mask in trace.samples:
        s = d.copy()
        if mask is not None:
            with np.load(trace.agent.tape.db.dst/"truth"/f"seg{s['packet']}.npz") as gt:
                truth = cv2.resize(gt[row["shape"]].astype(np.uint8), SIZE,
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
                s.update(gt_px=int(truth.sum()), iou=(mask & truth).sum()/max(1, (mask | truth).sum()))
        out.append(s)
    assert out
    for d in out+trace.adoptions:
        if d["detected"]:
            delta = np.array([d["x"]-row["dest_x"], d["y"]-row["dest_y"], d["z"]-.024])
            d.update(xyz_mm=np.linalg.norm(delta)*1000, shape_ok=int(d["name"] == row["shape"]))
    return out


def worker(i):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ledger.ROOT = Path("/kaggle/temp/episodes")
    net = frozen(DATA)
    tables = [[] for _ in NAMES]
    with rig() as args:
        if i == 0:
            import ultralytics
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB, python=sys.version,
                mujoco=args[0].mj.__version__, torch=str(torch.__version__), opencv=cv2.__version__,
                numpy=np.__version__, ultralytics=ultralytics.__version__, weight=DATA["weight"],
                allocation=ledger.filehash(Path("allocation.json")), depth=ledger.policy.DEPTH_SHA,
                workers=3, confidence=THRESHOLD, dt=args[0].m.opt.timestep, hz=30, deadline=30)))
        if JOB == "loop-dev":
            cases = (*checks.negative.NEG, "thin", "touch", "missing_target", "missing_bin")
            for j, case in enumerate(cases):
                if j % 3 == i:
                    for key in "CD":
                        trace = Trace(key, net)
                        with trace.active():
                            test = checks.dry(args, case, DATA["neg_start"]+j, key)
                        tables[-1].append(dict(test, calls=len(trace.samples)))
                        assert not test["danger"] and not test["issued"], test
        for item in DATA["jobs"][JOB][i::3]:
            initial = None
            for key in DATA["labels"]:
                trace = Trace(key, net)
                with trace.active():
                    trial = run.run(args, item, key)
                row = trial[0][0]
                agent = trace.agent
                initial = initial or row["initial"]
                assert initial == row["initial"]
                for table, rows in zip(tables[:8], trial, strict=True):
                    table.extend(rows)
                more = (getattr(agent, "checklog", []), getattr(agent, "decisions", []),
                        score(trace, row), trace.adoptions)
                for table, rows in zip(tables[8:12], more, strict=True):
                    table.extend(dict(track=row["track"], **x) for x in rows)
                h.write(f"progress{i}.csv", tables[0])
    return tables


if __name__ == "__main__":
    import phase05_yolo_check as pin
    Path("/kaggle/temp/so101_yolo_cpu/Ultralytics").mkdir(exist_ok=True, parents=True)
    os.environ.update(YOLO_OFFLINE="True", YOLO_AUTOINSTALL="False", PIP_QUIET="1")
    pin.install(next(pin.ROOT.rglob(pin.WHEEL)))
    parallel(worker, NAMES)
    pack()
