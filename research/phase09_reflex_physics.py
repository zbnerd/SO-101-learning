"""9r-m. Read-only replay of *issued* closure prefixes, subject to the original supervisor."""
from copy import copy
from io import BytesIO
from pathlib import Path
from time import sleep
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from phase09_fsm_task import Stop,cam
from phase09_range import bins
from phase09_reflex_control import statistics
from phase09_reflex_sense import base,Gauge


def change(t,mode):
    m=t.m
    u,v=t.ua[5],t.va[5]
    if mode=="gain":
        m.actuator_gainprm[u,0]*=.5
        m.actuator_biasprm[u,1]*=.5
    elif mode=="damping":
        m.dof_damping[v]*=2
    elif mode=="torque":
        m.actuator_forcerange[u]*=.5
    elif mode=="friction":
        m.geom_friction[t.pads,0]*=.75
    elif mode=="soft":
        m.geom_solref[t.pads,0]*=2
    else:
        assert mode=="native"


class Prefix(Gauge):
    def mj_step(self,m,d):
        if d is self.t.d and self.steps>=self.manager.limit:
            raise Stop("end_record")
        super().mj_step(m,d)
        if d is self.t.d and self.steps==self.manager.limit:
            raise Stop("end_record")


class Replay(base.Hybrid):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close":
            return super().grasp_segment(stage,goal,z,count,log)
        self.limit=min(self.limit,self.tape.steps+1000)
        # Switch only the clone's plant, not the planner, state or judge.
        with patch.object(self.t,"m",copy(self.t.m)),patch.object(base.policy,"predict",self.fixed):
            change(self.t,self.mode)
            return super().grasp_segment(stage,goal,z,count,log)

    def fixed(self,*args):
        return self.reference[self.tape.steps].copy()


def worker(index):
    sleep(index*.6)
    data=[]
    source,=Path("/kaggle/input").rglob("fixed_3700000.npz")
    with ZipFile(source.parents[1]/"full.zip") as contents,base.rig() as args:
        t=args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            for group,seed in base.PROTO["dev"][index::3]:
                scene=base.build(group,seed)
                for kind in ("bc","act","fsm"):
                    label="fsm" if kind=="fsm" else kind+"_real4367_jaw"
                    with np.load(BytesIO(contents.read(f"{group}_{seed}_{label}.npz"))) as file:
                        cmd=file["commands"]
                    for mode in ("native","gain","damping","torque","friction","soft"):
                        a=Replay(*args,seed)
                        a.connect("fsm" if kind=="fsm" else "jaw",kind,None,renderer,np.zeros((900,8,6)))
                        a.tape=Prefix(t,a)
                        a.preview_only=False
                        a.rec["shape"]=scene.shape
                        a.mode,a.reference,a.limit=mode,cmd,len(cmd)
                        a.boundaries={}
                        with patch.object(bins,"layout",return_value=scene.props(cam.scene.prop)):
                            rec,tape=a.perform(home=True)
                        assert tape.samples and np.array_equal(tape.actions,cmd[:tape.steps])
                        r=dict(seed=seed,kind=kind,mode=mode,reason=rec["reason"],n=len(tape.samples),
                               requested=a.limit-a.close_index,commands=base.identity(np.array(tape.actions)),
                               end_rad=tape.samples[-1][4],push_mm=tape.push,**statistics(tape.samples))
                        data.append(r)
                        print("OK",seed,kind,mode,r["reason"],r["closure_peak"],flush=True)
    return (data,)


if __name__=="__main__":
    base.parallel(worker,("physics",))
