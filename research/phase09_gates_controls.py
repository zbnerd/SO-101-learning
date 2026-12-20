"""Prior to independent validation. Negative fixtures stop at the dispatch boundary."""
import json
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch
from phase09_gates_shadow import NEG,make_scene,data_for
from phase09_gates_control import Trial, LABELS, view, motion, fb, cam, bins, Stop
from phase09_gates_probe import h, parallel, rig, layout, fixtures
from phase09_sight_protocol import START,layout as generate


def check(args,s,label,case):
    t,r,p,model=args
    a=Trial(*args,s)
    a.label=label
    a.looks,a.views,a.plans=[],[],[]
    a.extra_view=0
    a.row,a.log={},[]
    a.connect("fsm","fsm",None,None,None)
    a.preview_only=False
    data=SimpleNamespace(snapshot=t.snapshot)
    def sensor(t_render,seed,frame,*rest):
        return data_for(data,t_render,seed,frame,case)
    def stop(*args,**kwargs):
        raise Stop("preview_boundary")
    a.authorize=stop
    with patch.object(t,"snapshot",sensor),patch.object(motion,"turn",side_effect=Stop("look_boundary")):
        try:
            a.prepare()
            raise AssertionError("unexpected execution")
        except Stop as err:
            reason=str(err)
    approved=any(e["state"]=="ESTIMATE_POSE" for e in a.events)
    assert t.d.time==0
    return dict(seed=s,policy=label,case=case,reason=reason,approve=int(approved),look_request=int(reason=="look_boundary"),
                start=int(reason=="preview_boundary"),danger=int(approved and case!="self_hide"),commands=0)


def options(t,r,p,s):
    packet,(_,before)=view.observe(t,r,s,0)
    q=fb.Robot.read(t)
    cloud,n=view.points(packet)
    rim=cloud[(cloud[:,2]>.043)&(cloud[:,2]<.055)]
    angles=np.arctan2(rim[:,1],rim[:,0])
    selected=view.choose(packet,(-1.4,1.4))
    for name,angle,shoulder,elbow in (("left",-1.4,0,0),("right",1.4,0,0),("shoulder",0,-.18,0),
                                      ("elbow",0,0,.18),("look_home",-.7,-.12,.12)):
        u=motion.yaw_path(q,angle)
        for j,change in ((1,shoulder),(2,elbow)):
            u[:-7,j]+=motion.arm.ramp(len(u)-7)*change
            u[-7:,j]+=change
        row=dict(seed=s,bin=before,action=name,angle=angle,shoulder=shoulder,elbow=elbow,
                 selected=int(angle==selected),rad=abs(np.diff(np.vstack([q.ctrl,u]),axis=0)).sum(),
                 duration=len(u)/30,points=len(cloud),blocked=n,rim=len(rim),sent=0)
        tic=perf_counter()
        try:
            status=motion.preview(p,q,u,row,packet)
        except Stop as exc:
            status=str(exc)
        row.update(status=status,ms=1000*(perf_counter()-tic),safe=int(status=="clear"),
                   expected_gain=float(np.mean(abs(angles)<.47)-np.mean(abs(np.angle(np.exp(1j*(angles+angle))))<.47))
                   if len(angles) and not (shoulder or elbow) else "")
        yield row


def worker(i):
    torch.set_num_threads(1)
    rows,actions=[],[]
    with rig() as args:
        t,r,p,model=args
        for ix,case in enumerate(NEG):
            for j in range(4):
                if (4*ix+j)%3!=i:
                    continue
                s=3940000+ix*100+j
                with patch.dict(START,{"narrow":s}):
                    scene=generate("narrow",s)
                if case=="self_hide":
                    scene=replace(scene,dest=(.211,-.048+.002*j,0.))
                make_scene(t,scene,s,case)
                for label in LABELS:
                    rows.append(check(args,s,label,case))
                print("DONE",s,flush=True)
        for row in [r for r in fixtures() if int(r["common"])][i::3]:
            s=int(row["seed"])
            t.configure(s,False)
            t.place(layout(row).props(cam.scene.prop))
            actions.extend(options(t,r,p,s))
            print("DONE",s,flush=True)
    if not i:
        (h.OUT/"runtime.json").write_text(json.dumps(dict(negative=NEG,mujoco=t.mj.__version__,dispatch=False)))
    return rows,actions


if __name__=="__main__":
    parallel(worker,("veto","options"))
