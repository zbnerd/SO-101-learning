"""10l. Only the registered modules can alter the recorded controller, never its vetoes."""
import json
import platform
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch

from phase09_adapt_dose import ScopedTask, verify_inputs
from phase09_grasp_handoff import policy
from phase10_choice_roll import Choice, receipt, models, layout, lib, OUTPUT
from phase10_choice import FIELDS
from phase10_hybrid_protocol import digest, ADDITIONAL, RESIDUAL
from phase10_jaw import JawTask, bases, load_bundle
from phase10_routes import Routes


class Improved(Routes, Choice):
    pass


class GatedJaw(JawTask):
    def grasp_segment(self,stage,*args):
        if self.summary.get("choice")!="transfer":
            return ScopedTask.grasp_segment(self,stage,*args)
        return super().grasp_segment(stage,*args)


class Hybrid(Choice, GatedJaw):
    """The selector hands off only the gripper. Corrections apply only to Diffusion."""
    def __init__(self,args,s,label,bundle,camera):
        super().__init__(args,s,label,bundle,camera)
        self.start,self.kind,self.weights = "fsm","fsm",None


def prepare(job):
    options = dict(context=None,bank=None,gpu={})
    bundle = load_bundle(job["jaw"]) if job["jaw"] else bases()
    if job["choice"]:
        f, = policy.INPUT.rglob("choice_gate.json")
        assert digest(f)==job["choice"]
        gate = json.loads(f.read_text())
        card = gate["cards"][0]
        assert gate["eligible"] and card["seed"]==43 and tuple(card["fields"])==FIELDS
        options.update(context=card,bank=models())
    if job["gpu"]:
        from phase09_extend_verify import load_gpu
        names = {k:"diffusion_full_"+k[2:]+"_43" for k in job["arms"] if k in ADDITIONAL}
        table = load_gpu(list(names.values()),job["gpu"])
        options.update(gpu={k:table[name] for k,name in names.items()})
    return dict(bundle=bundle,**options)


def build(args,s,k,camera,cfg,bundle,bank,context,gpu):
    if k in RESIDUAL:
        return JawTask(args,s,k,bundle,camera)
    if k=="hybrid":
        task = Hybrid(args,s,cfg["correction"],bundle,camera)
    else:
        cls = Improved if k in ("route","route_ft") else Choice
        task = cls(args,s,k if k in ("A","D","E") else "E",{},camera)
    if k in ("select","hybrid"):
        task.equip("ppo",context,bank,camera)
    elif k in ("scratch","transfer","route_ft",*ADDITIONAL):
        w = gpu[k] if k in ADDITIONAL else bundle["scratch" if k=="scratch" else "full"][1]
        task.connect("jaw","diffusion",w,camera,bundle["noise"])
        task.tape = lib.Record(task.t,task)
    elif k not in ("A","D","E","route"):
        raise ValueError(k)
    return task


def measure(task,scene,g,k):
    # Passive meter after each real integration. No effect on the supervisor or reward.
    energy, elapsed, count = 0.,0.,0
    advance, infer = task.tape.mj_step, policy.predict
    def physics(m,d):
        nonlocal energy
        t = d.time
        try:
            return advance(m,d)
        finally:
            if d is task.t.d and d.time>t:
                power = d.qfrc_actuator[task.t.va]*d.qvel[task.t.va]
                energy += float(np.sum(np.abs(power)))*(d.time-t)
    def timed(*args,**kwargs):
        nonlocal elapsed,count
        start = perf_counter()
        try:
            return infer(*args,**kwargs)
        finally:
            elapsed += perf_counter()-start
            count += 1
    with patch.object(task.tape,"mj_step",physics),patch.object(policy,"predict",timed):
        row,events,steps = receipt(task,scene,g,k)
    row.update(work_j=energy,model_calls=count,model_ms=1e3*elapsed,
               moves=len(task.looks),replans=sum(p.get("method")=="patch" for p in task.plans),
               mean_pad_n=np.mean([max(x[:2]) for x in task.tape.forces]) if task.tape.forces else None)
    obs = [r for r in task.readings if r["state"]=="OBSERVE"]
    if obs:
        row.update(home_clear=int(obs[0]["top"]=="clear"),seen=int(obs[-1]["why"]=="clear"))
    row["incident"] |= int("overload" in (row["reason"] or ""))
    return row,events,steps,[dict(track=row["track"],**p) for p in task.plans]


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.6*index)
    job = json.loads(Path("hybrid.json").read_text())
    assets = prepare(job)
    results = ([],[],[],[])
    with lib.rig() as args:
        t = args[0]
        if index==0:
            (OUTPUT/"runtime.json").write_text(json.dumps(dict(job=job,mujoco=t.mj.__version__,
                python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                dt=t.m.opt.timestep),indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            todo = job["scenes"][index::3]
            for group,seed in todo:
                scene = layout(group,seed)
                checks = []
                for k in job["arms"]:
                    a = build(args,seed,k,camera,job,**assets)
                    row,*rest = measure(a,scene,group,k)
                    checks.append((row["initial"],row["scene"]))
                    results[0].append(row)
                    for dest,src in zip(results[1:],rest,strict=True):
                        dest.extend(src)
                    print("worker",index,len(results[0]),"/",len(todo)*len(job["arms"]),flush=True)
                assert len(set(checks))==1
                lib.h.write(f"progress{index}.csv",results[0])
    return results


if __name__=="__main__":
    verify_inputs()
    lib.parallel(worker,("trials","events","steps","plans"))
    lib.pack()
