"""Kaggle CPU. Compact plot coordinates for the first paired Test scene only."""
import json
from time import sleep

import numpy as np
import torch

from phase09_compare import KINDS, LIMIT, ScoredStream, ScoredTask, h, parallel, rig
from phase09_scale_roll import read, rollout
from phase09_scale_test import FIRST


class Recorder:
    """Sample the existing dispatcher before each control interval. Never write a control."""
    def __init__(self,t):
        self.api = t.mj
        self.world = t.d
        self.steps = 0
        self.samples = []

    def __getattr__(self,name):
        return getattr(self.api,name)

    def mj_step(self,m,d):
        if d is self.world:
            if self.steps%20==0:
                self.samples.append(d.qpos.copy())
            self.steps+=1
        return self.api.mj_step(m,d)


def plot(t,kind,samples,steps,initial,stop,states):
    q = np.array([*samples,t.d.qpos.copy()])
    addr = t.m.jnt_qposadr[t.m.joint("block_free").id]
    assert (steps+19)//20==len(samples) and len(states)==len(q)
    coords = np.concatenate([q[:,t.qa],q[:,addr:addr+7]],axis=1)
    assert np.isfinite(coords).all()
    result = dict(seed=FIRST,label=kind,initial=initial,stop=stop,substeps=steps,
                  dt=t.m.opt.timestep,shape="round_bin",scale=1_000_000,
                  bin=np.r_[t.m.body("round_bin").pos,t.m.body("round_bin").quat].tolist(),
                  pose=np.rint(coords*1_000_000).astype(int).tolist(),phase=states)
    (h.OUT/f"path_{kind}.json").write_text(json.dumps(result,separators=(",",":")))


@torch.inference_mode()
def worker(index):
    sleep(.75*index)
    torch.set_num_threads(1)
    with rig() as inputs:
        t=inputs[0]
        if index==0:
            a=ScoredTask(*inputs,FIRST)
            a.tape=ScoredStream(t,a)
            rec,tape=a.perform(home=True)
            plot(t,"classic",tape.qpos,tape.steps,tape.audit.digest,rec["end"],
                 [f["fsm"] for f in tape.frames]+[rec["end"]])
        label=KINDS[index]+"_100"
        kind,weights,_=read(label)
        sensor=Recorder(t)
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            t.mj=sensor
            try:
                pair,_=rollout(t,camera,FIRST,label,kind,weights,True,LIMIT)
            finally:
                t.mj=sensor.api
        assert sensor.steps==pair[1]["steps"]
        plot(t,label,sensor.samples,sensor.steps,pair[1]["initial"],pair[1]["stop"],
             ["LINEAR"]*len(sensor.samples)+[pair[1]["stop"]])
        return (pair,)


if __name__=="__main__":
    parallel(worker,("display_check",))
