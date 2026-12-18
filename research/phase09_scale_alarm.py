"""Kaggle CPU. Locate a recorded contact in the final integration interval, scoring only."""
from copy import copy
import json

import numpy as np
import torch
from phase09_scale_roll import FIRST, LIMIT, audit_contacts, h, read, rig, rollout


class LastStep:
    def __init__(self,t):
        self.api, self.world = t.mj, t.d
        self.before = None

    def __getattr__(self,name):
        return getattr(self.api,name)

    def mj_step(self,m,d):
        if d is self.world:
            self.before = d.qpos.copy()
        return self.api.mj_step(m,d)


def contacts(t):
    table = t.m.geom("table").id
    return dict(pairs=audit_contacts(t),
        table_gaps_mm=[1000*float(c.dist) for c in t.d.contact if table in c.geom
                       and any(t.m.body_rootid[t.m.geom_bodyid[g]]==t.m.body("base").id for g in c.geom)])


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    with rig() as inputs:
        t=inputs[0]
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            report={}
            for key in ("act_100","bc_100"):
                kind,weights,_=read(key)
                recorder=LastStep(t)
                t.mj=recorder
                try:
                    pair,_=rollout(t,renderer,FIRST,key,kind,weights,True,LIMIT)
                finally:
                    t.mj=recorder.api
                r=pair[1]
                assert r["stop"]=="collision_alarm"
                row=dict(seed=FIRST,steps=r["steps"],initial=r["initial"],stop=r["stop"],
                         cached=contacts(t),dt=t.m.opt.timestep)
                shadow=copy(t)
                shadow.d=copy(t.d)
                for name,q in (("before",recorder.before),("after",t.d.qpos.copy())):
                    for rounding in (False,True):
                        shadow.d.qpos[:]=q
                        if rounding:
                            shadow.d.qpos[t.qa]=np.round(q[t.qa],6)
                        t.mj.mj_forward(t.m,shadow.d)
                        row[name+("_rounded" if rounding else "")]=contacts(shadow)
                row["plot_before_urad"]=np.rint(recorder.before[t.qa]*1.e6).astype(int).tolist()
                report[key]=row
        (h.OUT/"alarm.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
