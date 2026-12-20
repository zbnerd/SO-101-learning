"""Instrument the six *development* scenes. No action modification or state restoration."""
from time import sleep
from unittest.mock import patch
import numpy as np
import torch
import phase09_pair_roll as base
from phase09_range import Record, h
from phase09_fsm_task import arm


class Gauge(Record):
    def __init__(self,*args):
        super().__init__(*args)
        self.samples=[]

    def mj_step(self,m,d):
        before=self.steps
        active=d is self.t.d and self.manager.c.state=="GRASP"
        try:
            return super().mj_step(m,d)
        finally:
            if active and self.steps>before:
                self.samples.append([self.steps,*self.last_force,self.load,d.qpos[self.t.qa[5]],
                                     d.ctrl[self.t.ua[5]]])


def sensors(track,samples):
    return [dict(track=track,step=n,left=l,right=r,load=load,angle=q,target=u)
            for n,l,r,load,q,u in samples]


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(index*.65)
    jobs,labels=base.candidates("dev")
    labels=[s for s in labels if s=="fsm" or s.endswith(("real34_jaw","real4367_jaw"))]
    table=base.models_for(labels,index)
    noise=torch.randn(900,8,6,generator=torch.Generator().manual_seed(803))
    assert arm.TOUCH==.15 and arm.FORCE_MAX==12
    trials,forces,actions=[],[],[]
    with base.rig() as args:
        t=args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for group,seed in jobs[index::3]:
                scene=base.build(group,seed)
                for label in labels:
                    model=label.split("_")[0]
                    a=base.Hybrid(*args,seed)
                    a.connect("fsm" if label=="fsm" else "jaw",model,table.get(label),camera,noise)
                    a.tape=Gauge(t,a)
                    a.boundaries={}
                    a.row,a.log={},[]
                    hist,images=[],[]
                    original=base.policy.predict
                    def record(k,w,q,rgb,epsilon,alpha):
                        hist.append(q.copy())
                        images.append(rgb.copy())
                        return original(k,w,q,rgb,epsilon,alpha)
                    with patch.object(base.policy,"predict",record):
                        row,_=base.measure(a,scene,group,label)
                    row.update(**a.boundaries)
                    trials.append(row)
                    forces.extend(sensors(row["track"],a.tape.samples))
                    actions.extend(dict(track=row["track"],**r) for r in a.records)
                    if label=="diffusion_real4367_jaw":
                        assert len(hist)==50
                        (h.OUT/"observations").mkdir(exist_ok=True)
                        np.savez_compressed(h.OUT/"observations"/f"fixed_{seed}.npz",q=hist,rgb=images,
                                            frame=[r["frame"] for r in a.records])
    return trials,forces,actions


if __name__=="__main__":
    base.parallel(worker,("trials","sensors","decisions"))
    base.pack()
