"""Replay four historical rejections. Counterfactual paths remain on the planner."""
from copy import copy
from time import sleep
from unittest.mock import patch
import json
import numpy as np
import torch
from phase09_range import measure,rig,parallel,h
from phase09_sight_task import Sight, motion
from phase09_sight_protocol import layout
from phase09_payload_motion import forecast,clear,certificate
from phase09_payload_cloud import held


class Link(Sight):
    def transport(self,plan):
        pl,u,why = super().transport(plan)
        if u is not None:
            original = pl.link_clear
            for name,params in (("original",{}),("plane",{}),("east",dict(offset=(.006,0))),
                                ("west",dict(offset=(-.006,0))),("north",dict(offset=(0,.006))),
                                ("south",dict(offset=(0,-.006))),("yaw+",dict(yaw=.12)),
                                ("yaw-",dict(yaw=-.12)),("higher",dict(height=.010))):
                pl.link_clear = clear if name=="plane" else original
                self.options.append(dict(seed=self.seed,method=name,status=forecast(pl,u,**params)))
            pl.link_clear = self.diagnose
        return pl,u,why

    def diagnose(self,pts,b,margin):
        old,new = certificate(pts,b,margin)
        if old<=0:
            t,pl = self.t,self.guard.instance
            # Read-only audit with hypothetical rejected q in a separate model data instance.
            d = copy(t.d)
            d.qpos[t.qa] = pl.p.d.qpos[pl.p.qa]
            t.mj.mj_forward(t.m,d)
            dist = 1.
            nearest = ""
            for i in pl.robot[~pl.mount]:
                g = pl.p.m.geom(i)
                name = pl.p.m.body(g.bodyid[0]).name
                if not name:
                    continue
                for k in np.flatnonzero(t.m.geom_bodyid==t.m.body(name).id):
                    for j in t.geoms[b.name]:
                        delta = t.mj.mj_geomDistance(t.m,d,k,j,.2,None)
                        if delta<dist:
                            dist,nearest = delta,name
            g = t.d.body("gripper")
            est = g.xpos+g.xmat.reshape(3,3)@pl.local
            self.witness.append(dict(seed=self.seed,stage=self.c.state,old_mm=old*1000,
                plane_mm=new*1000,nearest=nearest,geometry_mm=dist*1000,
                bin_mm=np.linalg.norm(b.center-t.d.body(b.name).xpos[:2])*1000,
                held_mm=1000*np.linalg.norm(t.d.body("block").xpos-est)))
        return old>0


def worker(i):
    torch.set_num_threads(1)
    sleep(.5*i)
    rows,options,witness = [],[],[]
    with rig() as args:
        if i==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__)))
        for seed in (3141007,3141009,3141011,3141013)[i::3]:
            a = Link(args,seed,"E")
            a.options,a.witness = options,witness
            rows.append(measure(a,layout("narrow",seed),"link","E")[0])
    return rows,options,witness


if __name__=="__main__":
    parallel(worker,("trials","options","witness"))
