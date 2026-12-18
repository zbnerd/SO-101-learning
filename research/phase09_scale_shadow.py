"""Kaggle CPU. Evaluate command rates on expert withdrawal states without actuating."""
from copy import copy
from time import perf_counter, sleep

import numpy as np
import torch

import phase09_policy as policy
from phase09_compare import SPLITS, LIMIT, Task, arm, rig, parallel
from phase09_scale_roll import read, SIZES, KINDS


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.8*index)
    first, n = SPLITS["check"]
    models = {f"{k}_{size}": read(f"{k}_{size}")[:2] for k in KINDS for size in SIZES}
    rows = []
    with rig() as inputs:
        t = inputs[0]
        with t.mj.Renderer(t.m, height=96, width=128) as renderer:
            for seed in range(first+index, first+n, 3):
                rec, tape = Task(*inputs, seed).perform(home=True)
                ix = [i for i,f in enumerate(tape.frames) if f["fsm"]=="RETRACT"]
                if not ix:
                    rows.append(dict(seed=seed,key="none",frames=0,reason=rec["reason"]))
                    continue
                assert ix[0] > 8 and np.all(np.diff(ix)==1)
                q = np.array(tape.qpos)
                u = np.array(tape.actions).reshape(-1,20,6)[:,-1]
                state = copy(t.d)
                noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
                outputs = {k: [] for k in models}
                timing = {k: 0. for k in models}
                camera = 0.
                for i in ix:
                    state.time = tape.frames[i]["time"]
                    state.qpos[:] = q[i]
                    t.mj.mj_forward(t.m,state)
                    before = perf_counter()
                    rgb = policy.observe(t.mj,renderer,t.opts,state)
                    camera += perf_counter()-before
                    history = q[i-np.arange(9)][:,t.qa].astype(np.float32)
                    for k,(kind,w) in models.items():
                        before = perf_counter()
                        outputs[k].append(policy.predict(kind,w,history,rgb,noise[i:i+1],0.))
                        timing[k] += perf_counter()-before
                outputs.update(expert=u[ix],persistence=q[ix][:,t.qa])
                for k, commands in outputs.items():
                    p = np.asarray(commands,dtype=float)
                    rates = arm.rates(u[ix[0]-1], p)
                    rows.append(dict(seed=seed,key=k,frames=len(ix),reason=rec["end"],
                        rmse_rad=np.sqrt(np.mean((p-u[ix])**2)),
                        outside=int(np.any((p<t.lo)|(p>t.hi),axis=1).sum()),
                        rate_ok=int((rates<=arm.MAX_RATE).all()),
                        speed=rates[0],accel=rates[1],jerk=rates[2],
                        camera_ms=1000*camera,predict_ms=1000*timing.get(k,0.),
                        guard_ms=rec["guard_ms"]))
    return (rows,)


if __name__=="__main__":
    parallel(worker, ("scale_shadow",))
