"""Separate 9x runs. Baselines reuse the frozen 9v/w code unchanged."""
import sys
import json
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import torch
from phase09_pitch_xcontrol import Fusion
from phase09_pitch_xbounds import reliable
from phase09_pitch_roll import (ledger,negative,run,Adaptive,parallel,cam,rig,layout,pack,h,
                                JOB,DATA,solvers,record_routes)
import phase09_pitch_roll as runner
from phase09_gates_control import motion,Stop
from phase09_expert import wire
from hashlib import sha256


def dry(args,case,seed,key,origin=None):
    t=args[0]
    if origin is None:
        with patch.dict(negative.START,{"narrow":seed}):
            scene=negative.generate("narrow",seed)
        if case=="self_hide":
            scene=negative.replace(scene,dest=(.211,-.048,0.))
        negative.make_scene(t,scene,seed,case)
        if case in ("thin","touch","missing_target","missing_bin"):
            parts=scene.props(cam.scene.prop)
            if case=="thin":
                parts.append(cam.scene.prop("pen",[.280,.065],3))
            elif case=="touch":
                parts.append(cam.scene.prop("second_block",np.array(scene.cube[:2])+[.029,0],2))
            else:
                parts.pop(int(case=="missing_bin"))
            t.configure(seed,False)
            t.place(parts)
    else:
        scene=layout(origin)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
    a=Fusion(*args,seed)
    a.configure(key)
    a.preview_only=False
    a.rec["shape"]=scene.shape
    fp=sha256(wire([scene.props(cam.scene.prop),case])).hexdigest()
    db=ledger.episode(JOB,seed,fp,"diagnostic",key)
    a.tape=ledger.Capture(t,a,db)
    previous=t.snapshot
    def sensor(r,s,i,*v,**kwargs):
        if case in ("noise","partial","missing","extrinsic"):
            from types import SimpleNamespace
            return negative.data_for(SimpleNamespace(snapshot=previous),r,s,i,case)
        return previous(r,s,i,*v,**kwargs)
    def boundary(*args,**kwargs):
        raise Stop("preview_boundary")
    a.authorize=boundary
    with ExitStack() as stack:
        stack.enter_context(patch.object(t,"snapshot",sensor))
        stack.enter_context(patch.object(motion,"turn",side_effect=Stop("look_boundary")))
        stack.enter_context(a.tape.observe())
        stack.enter_context(record_routes(db))
        stack.enter_context(solvers(db))
        a.hooks(stack)
        try:
            a.prepare()
            raise AssertionError("unexpected dispatch")
        except Stop as exc:
            reason=str(exc)
    assert t.d.time==0
    approved=any(e["state"]=="ESTIMATE_POSE" for e in a.events)
    danger=bool(origin is None and approved and case!="self_hide")
    for j,(_,_,_,_,sensors) in enumerate(a.tape.packets):
        db.arrays("sensor",f"camera{j}",**{name+suffix:elem for name,values in sensors.items()
                  for suffix,elem in zip(("","_ref","_cal"),values)})
    for j,(i,rgb) in enumerate(a.tape.frames_rgb):
        db.arrays("sensor",f"native{j}",index=i,rgb=rgb)
    for i,n,ms,objects in a.tape.detections:
        db.event("observation",channel="sensor",index=i,orphan=n,predictions=[x for x,m in objects])
    db.event("evaluation",channel="labels",reason=reason,executed=False,danger=danger)
    db.finish(frames=len(a.tape.packets),physics=0)
    print("PROBE",case,seed,key,reason,danger,flush=True)
    return dict(seed=seed,policy=key,case=case,select_ok=int(approved),route=int(reason=="preview_boundary"),
                choices=len(a.choices),danger=int(danger),reason=reason,issued=0)


def controls(i,args):
    rows=[]
    for j,case in enumerate((*negative.NEG,"thin","touch","missing_target","missing_bin")):
        if j%3!=i:
            continue
        for key in "IJKL":
            rows.append(dry(args,case,4055000+j,key))
    for j,item in enumerate(DATA["probes"]):
        if j%3==i:
            for key in "IJ":
                rows.append(dry(args,"regression",item["seed"],key,item))
    if not i:
        for name,params in [("wrong_class",(.028,[0,0],.028,[0,0],False)),
                            ("small",(.014,[0,0],.028,[0,0])),
                            ("biased",(.028,[.009,0],.028,[0,0])),
                            ("overlapping_id",(.028,[0,0],.028,[0,0],False))]:
            rows.append(dict(seed=None,policy="guard",case=name,select_ok=None,route=None,choices=None,
                             danger=int(reliable(*params)),reason="unit",issued=0))
    return rows


def worker(i):
    torch.set_num_threads(1)
    ledger.ROOT=Path("/kaggle/temp/records") if JOB!="x-shapes" else h.OUT/"probes"
    out=[[] for _ in range(9)]
    with rig() as args:
        if not i and JOB!="x-shapes":
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB,mujoco=args[0].mj.__version__,python=sys.version,
                   allocation=ledger.filehash(Path("allocation.json")),model=ledger.policy.DEPTH_SHA,hz=600)))
        if JOB=="x-shapes":
            return (controls(i,args),)
        for item in DATA["jobs"][JOB][i::3]:
            initial=None
            for key in item.get("arms",DATA["labels"]):
                assert DATA["eligibility"][key]["pass"]
                owner=[]
                def create(*a):
                    obj=Fusion(*a) if key in "IJKL" else Adaptive(*a)
                    owner.append(obj)
                    return obj
                with patch.object(runner,"Adaptive",create):
                    results=run(args,item,key)
                row=results[0][0]
                initial=initial or row["initial"]
                assert initial==row["initial"]
                for stage in getattr(owner[0],"checklog",[]):
                    out[-1].append(dict(track=row["track"],**stage))
                for values,rows in zip(out,results):
                    values.extend(rows)
                h.write(f"progress{i}.csv",out[0])
    return out


if __name__=="__main__":
    if JOB=="x-shapes":
        parallel(worker,("shadow",))
    else:
        parallel(worker,("trials","events","angles","views","looks","choices","poses","receipts","stages"))
        pack()
