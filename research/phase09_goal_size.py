"""Frozen ACT jaw. Separate scene admission, closed-loop contact and RGB-only sensitivity."""
from copy import copy
from pathlib import Path
from time import sleep
from unittest.mock import patch

import numpy as np
import torch

import phase09_catalog as catalog
from phase09_compare import LIMIT, h, parallel, rig
from phase09_fsm_task import Stop, cam, lift
from phase09_grasp_handoff import Handoff, inputs
from phase09_scale_roll import identity, policy, read

SIZES = (28,20,25,30,35)
FIRST = 2963000


def sized_table(mm):
    # Only the main physical scene changes. Compile inertia, bounds and geometry
    # together. Restore defaults before constructing the observation-only planner.
    class Table(cam.ParkedRig):
        def __init__(self):
            half = h.obj.HALF.copy()
            half[h.obj.ITEMS.index("block")] = mm/2000
            with patch.object(h.obj,"HALF",half):
                super().__init__()
            np.testing.assert_allclose(self.m.geom("block_shape").size,mm/2000,atol=1e-9)
            np.testing.assert_allclose(self.m.body("block").mass,.026)

        def place(self,layout):
            with patch.dict(catalog.SIZES,{"block":(mm,catalog.SIZES["block"][1])}):
                super().place(layout)
            np.testing.assert_allclose(self.d.body("block").xpos[2],mm/2000+.0005)
    return Table


class Closure(Handoff):
    def adaptive(self,pre,log):
        self.record = log
        return super().adaptive(pre,log)

    def go(self,state):
        if state=="VERIFY_GRASP":
            raise Stop("closure_end")
        super().go(state)


def vision_only(a,renderer):
    """Post-run renderer only. No integration, approval or command application."""
    t = a.t
    data = copy(t.d)
    rows = []
    i = a.entries["close"]["frame"]
    g = t.m.geom("block_shape")
    nominal = g.size.copy()
    try:
        for phase,frame in (("above",i-48),("close",i)):
            history = inputs(a.tape.qpos[frame][t.qa],
                             [q[t.qa] for q in a.tape.qpos[frame-8:frame]])
            for mm in SIZES:
                data.qpos[:] = a.tape.qpos[frame]
                data.time = a.tape.frames[frame]["time"]
                g.size[:] = mm/2000
                data.joint("block_free").qpos[2] += (mm-28)/2000
                t.mj.mj_forward(t.m,data)
                rgb = policy.observe(t.mj,renderer,t.opts,data)
                u = policy.predict("act",a.weights,history,rgb,a.noise[frame:frame+1],0.)
                if mm==28:
                    ref = rgb.copy()
                    neutral = u[-1]
                    if phase=="close":
                        assert identity(rgb)==a.records[0]["rgb"]
                        assert float(neutral)==a.records[0]["jaw_cmd"]
                changed = (rgb!=ref).any(axis=-1).sum(axis=(1,2))
                rows.append(dict(seed=a.seed,phase=phase,frame=frame,mm=mm,
                                 history=identity(history),top_px=changed[0],wrist_px=changed[1],
                                 rad=u[-1],relative_mrad=1000*float(u[-1]-neutral)))
    finally:
        g.size[:] = nominal
    return rows


def run(args,seed,mm,kind,renderer,weights,noise):
    a = Closure(*args,seed)
    a.record = []
    a.connect("fsm" if kind=="fsm" else "jaw",kind,weights,renderer,noise)
    rec,tape = a.perform(home=True)
    entry = a.entries.get("close",{})
    before = [x for x in a.record if x["stage"]=="lower"]
    end = [x for x in a.record if x["stage"]=="close"]
    row = dict(seed=seed,mm=mm,policy=kind,reason=rec["reason"],state=rec["failure"],
               width_est_mm=rec.get("width_mm"),entered=int(bool(entry)),
               prefix=entry.get("command_sha",""),steps=tape.steps,
               full=int(rec["reason"]=="closure_end"),finished_frames=len(end),
               trigger=int(len(end)>=3 and all(x["same_cube"] for x in end[-3:])),
               permit=0,peak_n=max((x["peak_n"] for x in end),default=0.),
               collision=rec["collision"])
    if row["full"]:
        assert len(end)==50
        verdict = lift.gate("finished",a.record,rec["width_mm"],[])
        row.update(verdict=verdict,permit=int(verdict=="bilateral_candidate"),
                   before_mm=before[-1]["gap_mm"],after_mm=end[-1]["gap_mm"],
                   command=end[-1]["jaw_cmd"],last_rad=end[-1]["jaw"])
    shadow = vision_only(a,renderer) if kind=="act" and mm==28 and entry else []
    return row,shadow


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.7*index)
    weights = read("act_100")[1]
    noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    trials,shadow = [],[]
    for mm in SIZES:
        # The upstream constructor serializes XML via a shared temporary name.
        # Keep different fixture sizes isolated across the three Kaggle workers.
        file = Path(f"/kaggle/temp/base_size_{index}.xml")
        with patch.object(catalog,"Path",lambda path:file), patch.object(
                cam,"ParkedRig",sized_table(mm)), rig() as args:
            t = args[0]
            with t.mj.Renderer(t.m,height=96,width=128) as renderer:
                for seed in range(FIRST+index,FIRST+6,3):
                    for kind in ("fsm","act"):
                        row,views = run(args,seed,mm,kind,renderer,weights,noise)
                        if kind=="fsm":
                            reference = row["prefix"]
                        assert row["prefix"]==reference
                        print(row,flush=True)
                        trials.append(row)
                        shadow.extend(views)
    return trials,shadow


if __name__=="__main__":
    parallel(worker,("size_trials","size_rgb"))
