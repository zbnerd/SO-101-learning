"""Benchmark identical observation options per concurrency level before PPO training."""
from time import perf_counter
import json
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import psutil
from gymnasium.utils.env_checker import check_env
import gymnasium as gym

from phase10_env import ObserveEnv, DIM
from phase09_range import h


def bench(task):
    i,n = task
    torch.set_num_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(DIM,32),torch.nn.Tanh(),torch.nn.Linear(32,7))
    env = ObserveEnv(group="bin",plan=True)
    rows = []
    try:
        env.reset(seed=3409000)
        proc = psutil.Process()
        begin = perf_counter()
        cpu = sum(proc.cpu_times()[:2])
        for j in range(i,12,n):
            seed = 3409000+j
            x,info = env.reset(seed=seed)
            tic = perf_counter()
            with torch.inference_mode():
                model(torch.tensor(x)).argmax()
            dt = perf_counter()-tic
            act = [1,2,3][j%3] if not x[19] else 3
            _,r,end,trunc,log = env.step(act)
            a = env.agent
            rows.append(dict(n=n,worker=i,seed=seed,action=act,**log,reset_s=env.reset_s,
                 render_s=env.render_s,infer_s=dt,propose_s=getattr(a,"candidate_s",0.),
                 route_s=getattr(a,"plan_s",0.),guard_s=a.tape.cost,
                 preview_s=sum(l.get("compute_ms",0.) for l in a.looks)*.001))
        return rows,begin,perf_counter(),sum(proc.cpu_times()[:2])-cpu,proc.memory_info().rss
    finally:
        env.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    rows,report = [],[]
    for n in (1,2,4):
        cold = perf_counter()
        with ProcessPoolExecutor(n,mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(bench,[(i,n) for i in range(n)]))
        wall = max(p[2] for p in parts)-min(p[1] for p in parts)
        data = [r for part in parts for r in part[0]]
        rows.extend(data)
        steps = sum(r["steps"] for r in data)
        report.append(dict(workers=n,seconds=wall,cold_s=perf_counter()-cold,
            physical_hz=steps/wall,ctrl_hz=steps/20/wall,decisions_s=len(data)/wall,
            episodes_s=len(data)/wall,cpu_pct=100*sum(p[3] for p in parts)/wall,
            rss_mb=sum(p[4] for p in parts)/1e6,cpus=os.cpu_count(),gpu=0,
            **{f"hours_{v}":wall*v/len(data)/3600 for v in (10000,100000,1000000)}))
        print(report[-1],flush=True)
        h.write("benchmarks.csv",report)
        h.write("timings.csv",rows)
    env = ObserveEnv()
    try:
        check_env(env,skip_render_check=True)
        x = env.reset(seed=3409100)[0]
        y = env.reset(seed=3409100)[0]
        np.testing.assert_allclose(x,y,atol=1e-6)
        assert np.isclose(env.agent.t.m.opt.timestep,1/600)
        (h.OUT/"api.json").write_text(json.dumps(dict(mujoco=env.agent.t.mj.__version__,
           gym=gym.__version__,torch=torch.__version__,check=True,step=1/600,repeat=20)))
    finally:
        env.close()
