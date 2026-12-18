"""9n ACT 100. Matched visual interventions and six-second diagnostic prefixes on Kaggle CPU."""
from copy import copy
import json
import platform
from time import sleep

import numpy as np
import torch

from phase09_compare import Task, parallel, rig
from phase09_scale_roll import FIRST, COUNT, bins, h, identity, policy, read, rollout

KEY = "act_100"
PAIRED = 6
HANDOFF = 45
LIMIT = 180
CASES = ("base", "absent", "cube_minus", "cube_plus", "bin_minus", "bin_plus",
         "freeze", "zero_history", "fsm_prefix", "wrist")
# Base XY in metres. Only the intervened coordinate is replaced.
CENTERS = {"cube": (.177, .150), "bin": (.112, -.229)}


def arrange(layout, subject, axis=0, mm=0):
    if subject == "absent":
        return layout[1:]
    if subject == "base":
        return layout
    i = {"cube": 0, "bin": 1}[subject]
    xy = layout[i]["xy"].copy()
    xy[axis] = CENTERS[subject][axis]+mm/1000
    return [dict(item, xy=xy) if j == i else item for j,item in enumerate(layout)]


def variants():
    yield "base", 0, 0
    yield "absent", 0, 0
    for obj, offsets in (("cube", (4,30)), ("bin", (30,))):
        for axis in (0,1):
            for offset in offsets:
                for sign in (-1,1):
                    yield obj, axis, sign*offset


def paired(t, renderer, weights, seed, frame, history):
    """Compare first action FK at fixed gripper angle, without moving the plant."""
    rows = []
    shape = ("round_bin","square_bin")[seed%2]
    layout = bins.layout(seed,shape)
    for subject,axis,mm in variants():
        t.configure(seed,False)
        t.place(arrange(layout,subject,axis,mm))
        if frame:
            t.d.qpos[t.qa] = history[0]
        t.mj.mj_forward(t.m,t.d)
        rgb = policy.observe(t.mj,renderer,t.opts,t.d)
        target = policy.predict("act",weights,history,rgb,None,0.).astype(float)
        if subject == "base":
            reference = rgb
            u0 = target
            again = policy.predict("act",weights,history,rgb,None,0.).astype(float)
            np.testing.assert_array_equal(target,again)
        state = copy(t.d)
        state.qpos[t.qa[:5]] = np.clip(target,t.lo,t.hi)[:5]
        t.mj.mj_forward(t.m,state)
        delta = 1000*(state.geom_xpos[t.pads].mean(axis=0)-t.tcp())
        pixels = np.any(rgb != reference,axis=-1).sum(axis=(1,2))
        rows.append(dict(seed=seed,frame=frame,shape=shape,subject=subject,axis="xy"[axis],mm=mm,
                         history=identity(history),rgb=identity(rgb),goal=identity(target),
                         top_pixels=pixels[0],wrist_pixels=pixels[1],
                         outside=int(np.any((target<t.lo)|(target>t.hi))),
                         rms_change_deg=np.degrees(np.mean((target-u0)**2)**.5),
                         dx_mm=delta[0],dy_mm=delta[1],dz_mm=delta[2],
                         **{f"u{j}_rad":v for j,v in enumerate(target)}))
    return rows


class Probe:
    """Only the scene initializer receives layout. No scene labels in the ACT inputs."""
    def __init__(self, case, commands):
        self.case,self.commands = case,commands
        self.history = None
        self.image = None

    def layout(self, layout):
        if self.case == "absent":
            return arrange(layout,"absent")
        if self.case.startswith(("cube_", "bin_")):
            item,sign = self.case.split("_")
            return arrange(layout,item,0,30 if sign=="plus" else -30)
        return layout

    def command(self,k,weights,history,rgb,noise):
        if k == HANDOFF:
            self.history = history.copy()
        if self.case == "fsm_prefix" and k < HANDOFF:
            # FSM holds the endpoint for each of the first 45 full intervals.
            return self.commands[k].copy(), False
        if self.case == "freeze":
            if k == 0:
                self.image = rgb.copy()
            rgb = self.image
        if self.case == "zero_history":
            history = np.repeat(history[:1],9,axis=0)
        u = policy.predict("act",weights,history,rgb,noise,0.).astype(float)
        if self.case == "wrist":
            u[4] = self.commands[k,4]
        return u, True


def history_at(q,k):
    return q[k-np.arange(9)].astype(np.float32)


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.8*index)
    _,weights,split = read(KEY)
    fixed,trials,frames = [],[],[]
    with rig() as inputs:
        t = inputs[0]
        if index == 0:
            meta = dict(key=KEY,sha256=weights["act"][2]["sha256"],python=platform.python_version(),
                        torch=torch.__version__,numpy=np.__version__,mujoco=t.mj.__version__,
                        dt=t.m.opt.timestep,limit=LIMIT,handoff=HANDOFF,cases=CASES,
                        first=FIRST,home_n=COUNT,paired_n=PAIRED,device="cpu")
            (h.OUT/"probe_runtime.json").write_text(json.dumps(meta,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in range(FIRST+index,FIRST+COUNT,3):
                assert seed not in split["train"]+split["validation"]
                q = t.configure(seed,False)[None].repeat(9,axis=0).astype(np.float32)
                fixed.extend(paired(t,camera,weights,seed,0,q))
            for seed in range(FIRST+index,FIRST+PAIRED,3):
                rec,tape = Task(*inputs,seed).perform(home=True)
                if len(tape.actions)<LIMIT*20:
                    trials.append(dict(seed=seed,case="expert_short",stop=rec["reason"]))
                    continue
                commands = np.asarray(tape.actions[:20*LIMIT]).reshape(LIMIT,20,6)
                assert np.all(commands[:HANDOFF]==commands[:HANDOFF,-1:])
                q = np.asarray(tape.qpos)[:,t.qa]
                for k in (HANDOFF,120):
                    fixed.extend(paired(t,camera,weights,seed,k,history_at(q,k)))
                for case in CASES:
                    probe = Probe(case,commands[:,-1])
                    (guard,raw),trace = rollout(t,camera,seed,KEY,"act",weights,True,LIMIT,probe=probe)
                    row = dict(seed=seed,case=case,shape=raw["shape"],expert_end=rec["end"],
                               initial=raw["initial"],first_rgb=raw["first_rgb"],first_target=raw["first_target"],
                               frames=raw["frames"],stop=raw["stop"],guard=guard["stop"],guard_steps=guard["steps"],
                               clipped=raw["clipped"],both=raw["bilateral"],wall_s=raw["wall_s"])
                    if probe.history is not None:
                        row["history_error_rad"] = abs(probe.history-history_at(q,HANDOFF)).max()
                    trials.append(row)
                    for f in trace:
                        f["case"] = case
                        if case == "absent":
                            for field in ("distance_mm","after_distance_mm","rise_mm"):
                                f[field] = None
                    frames.extend(trace)
                    print(seed,case,row["frames"],row["stop"],flush=True)
    return fixed,trials,frames


if __name__=="__main__":
    parallel(worker,("probe_pairs","probe_trials","probe_frames"))
