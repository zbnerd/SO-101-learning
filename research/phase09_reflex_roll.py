"""Frozen jaw delegation through the unchanged 9r-g handoff and 9m supervisor."""
import json
from pathlib import Path
import sys
from time import perf_counter,sleep
from unittest.mock import patch

import numpy as np
import torch
from phase09_reflex_control import Jaw,blend,statistics
from phase09_reflex_noise import forecast,draw
from phase09_reflex_sense import Gauge,sensors,arm,base


def plan(job):
    groups={"slow":("A",8,["bc","act"]),"drive":("D",10,["bc","act"]),
            "chunk":("C",8,["act","diffusion"]),"random":("B",8,["diffusion"])}
    if job=="repeat":
        # Paired exploratory audit, excluded from validation and independent candidate selection.
        return base.PROTO["dev"],["diffusion_B4_N"+str(n) for n in (804,805,806)]+["diffusion_C7_trace"]
    if job in groups:
        letter,n,models=groups[job]
        labels=[f"{k}_{letter}{i}" for k in models for i in range(1,n+1)]
        if job=="random":
            labels+=["diffusion_S4","diffusion_S16","diffusion_B1b","diffusion_B1c"]
        return base.PROTO["dev"],labels
    return config["jobs"][job],config["labels"]


def layout(group,seed):
    if str(seed) in base.PROTO["scenes"]:
        return base.build(group,seed)
    with patch.dict(base.old.START,{group:seed}):
        scene=base.old.layout(group,seed)
    assert base.fingerprint(scene)==config["scenes"][str(seed)]
    return scene


class Controlled(base.Hybrid):
    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close" or self.start=="fsm":
            return super().grasp_segment(stage,goal,z,count,log)
        previous=self.t.d.ctrl[self.t.ua]
        self.nominal=arm.closure(self.p,previous,goal,"adaptive")
        if self.nominal is None:
            return super().grasp_segment(stage,goal,z,count,log)
        self.jaw_filter=Jaw(previous[5])
        self.second_filter=Jaw(previous[5])
        self.bank={}
        self.correlated=None
        self.predict=base.policy.predict
        with patch.object(base.policy,"predict",self.choose):
            return super().grasp_segment(stage,goal,z,count,log)

    def generate(self,q,rgb,eps,frame,j,pads):
        mode=next((m for m in self.modes if m[0] in "BS"),"")
        chunk=next((m for m in self.modes if m.startswith("C")),"")
        prev=self.jaw_filter.u[-1]
        ensemble=chunk in ("C4","C5","C6","C7")
        if self.kind=="bc" or not (mode or chunk):
            return self.predict(self.kind,self.weights,q,rgb,eps,0.),0,1,frame,1
        length={"C1":2,"C2":4,"C3":8}.get(chunk,1)
        if chunk=="C8":
            contact=self.jaw_filter.seen or any(max(pair)>=arm.TOUCH for pair in pads)
            length=1 if contact else 4
        self.bank={k:v for k,v in self.bank.items() if j-k<8}
        if self.bank and j-max(self.bank)<length:
            k=max(self.bank)
            return self.bank[k][j-k],j-k,1,frame-j+k,0
        ix=frame
        if mode=="B3":
            ix=j
            eps=self.noise[j:j+1]
        if mode=="B4":
            ix=0
            eps=self.noise[0:1]
        if mode=="B5":
            if self.correlated is not None:
                eps=.9*self.correlated+(1-.9**2)**.5*eps
            self.correlated=eps
        if mode=="B8":
            eps=torch.zeros_like(eps)
            ix=-1
        last=None
        if mode=="B6" and self.bank:
            age=j-max(self.bank)
            last=self.bank[max(self.bank)][np.minimum(np.arange(8)+age-1,7)][None]
        size=4 if mode=="B7" else 1
        if size>1:
            # Four disjoint streams indexed by time, independent of layout or outcomes.
            indices=[frame+offset for offset in (0,60,120,180)]
            eps=self.noise[indices]
        if self.kind=="act":
            eps=None
        seq=forecast(self.weights[self.kind],np.repeat(q[None],size,axis=0),
                     np.repeat(rgb[None],size,axis=0),eps,{"S4":4,"S16":16}.get(mode,8),last)
        choice=0
        if size>1:
            valid=(self.p.lo[5]<=seq[:,0,5])&(seq[:,0,5]<=self.p.hi[5])
            cost=abs(seq[:,0,5]-prev)+.2*abs(np.diff(seq[:,:,5])).mean(1)
            # If all are invalid the unchanged preview rejects the first command.
            choice=int(np.argmin(np.where(valid,cost,np.inf)))
            ix=indices[choice]
        self.bank[j]=seq[choice]
        values=[v[j-k] for k,v in self.bank.items()] if ensemble else [self.bank[j][0]]
        result=blend(chunk,values,prev) if ensemble else values[0]
        return result,0,len(values),ix,size

    def choose(self,kind,weights,q,rgb,eps,alpha):
        start=perf_counter()
        j=len(self.records)
        step=self.tape.steps//20
        pads=[x[1:3] for x in self.tape.samples[-20:]]
        controls=[s for s in self.modes if s[0] in "AD"] or ["base"]
        raw,pos,members,ix,draws=self.generate(q,rgb,eps,step,j,pads)
        raw=raw.astype(float)
        latest=self.bank[max(self.bank)][pos,5] if self.bank else raw[5]
        end=perf_counter()
        u=raw.copy()
        assert len(controls)<=2
        for mode,controller in zip(controls,(self.jaw_filter,self.second_filter)):
            u[5]=controller.change(mode,u[5],q[0,5],self.nominal[j,5],pads)
        # In the cascade the first-stage limit also uses the last *sent* target.
        self.jaw_filter.u[-1]=u[5]
        self.extra.append(dict(latest=latest,blend_change=int(abs(latest-raw[5])>1e-8),raw=raw[5],filtered=u[5],intervention=int(abs(raw[5]-u[5])>1e-8),
                               pos=pos,members=members,noise_index=ix,draws=draws,noise_seed=self.rng if kind=="diffusion" else "",
                               inference_ms=1000*(end-start),control_ms=1000*(perf_counter()-start)))
        return u


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.65*index)
    job=sys.argv[1]
    jobs,labels=plan(job)
    keys={label:label.split("_")[0]+"_real4367_jaw" for label in labels if label!="fsm"}
    table=base.models_for(set(keys.values()),index)
    trials,forces,actions,events=[],[],[],[]
    assert arm.TOUCH==.15 and arm.FORCE_MAX==12
    with base.rig() as args:
        t=args[0]
        if not index:
            manifest=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
                          mujoco=t.mj.__version__,dt=t.m.opt.timestep,job=job,
                          weights=base.PROTO["sources"],workers=3,controllers=labels,jobs=jobs)
            (base.h.OUT/"runtime.json").write_text(json.dumps(manifest,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for ordinal in range(index,len(jobs),3):
                group,seed=jobs[ordinal]
                scene=layout(group,seed)
                for label in labels:
                    kind,*modes=label.split("_")
                    a=Controlled(*args,seed)
                    a.rng=next(({"B1":804,"B1b":805,"B1c":806,"B2":9901+ordinal}[s] for s in modes
                                if s in ("B1","B1b","B1c","B2")),803)
                    a.rng=next((int(s[1:]) for s in modes if s.startswith("N")),a.rng)
                    a.connect("fsm" if label=="fsm" else "jaw",kind,table.get(keys.get(label)),camera,draw(a.rng))
                    a.tape=Gauge(t,a)
                    a.boundaries={}
                    a.row,a.log,a.extra,a.modes={},[],[],modes
                    row,ev=base.measure(a,scene,group,label)
                    assert len(a.records)==len(a.extra)
                    row.update(scene=base.fingerprint(scene),scope=a.start,delegated=int(bool(a.records)),
                               learned=sum(r["applied"] for r in a.records),**a.boundaries,**statistics(a.tape.samples))
                    trials.append(row)
                    events.extend(ev)
                    forces.extend(sensors(row["track"],a.tape.samples))
                    actions.extend(dict(track=row["track"],**r,**add) for r,add in zip(a.records,a.extra))
                base.h.write(f"progress{index}.csv",trials)
    return trials,forces,actions,events


config=json.loads(Path("study.json").read_text()) if Path("study.json").exists() else {}
if __name__=="__main__":
    base.parallel(worker,("trials","sensors","decisions","events"))
    base.pack()
