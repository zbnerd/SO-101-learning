"""Paired Kaggle CPU assessment. Only a validated, pre-frozen subset can run on held-out scenes."""
import json
from pathlib import Path
import sys
from time import sleep
import numpy as np
import torch

from phase09_gates_control import Trial, LABELS
from phase09_gates_probe import layout
from phase09_reflex_roll import Gauge,base,draw


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(index*.4)
    job=sys.argv[1]
    plan=json.loads(Path("allocation.json").read_text())
    labels=plan["labels"]
    assert (job=="development" or all(plan["eligibility"][k]["pass"] for k in labels))
    key="diffusion_real4367_jaw"
    models=base.models_for([key],index) if "G" in labels else {}
    rows,events,views,looks,paths=[],[],[],[],[]
    jobs=plan["jobs"][job]
    with base.rig() as args:
        t=args[0]
        if not index:
            (base.h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,dt=t.m.opt.timestep,
                    python=sys.version,numpy=np.__version__,torch=str(torch.__version__),labels=labels,
                    weights=base.PROTO["sources"],job=job,workers=3)))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for item in jobs[index::3]:
                scene=layout(item)
                initial=None
                for label in labels:
                    s=int(item["seed"])
                    a=Trial(*args,s)
                    a.label=label
                    a.rng=803
                    a.connect("jaw" if label=="G" else "fsm","diffusion" if label=="G" else "fsm",
                              models.get(key),camera,draw(a.rng))
                    a.tape=Gauge(t,a)
                    a.boundaries={}
                    a.row,a.log,a.extra,a.modes={},[],[],["C7"] if label=="G" else []
                    row,ev=base.measure(a,scene,item["group"],label)
                    if initial is None:
                        initial=row["initial"]
                    assert initial==row["initial"]
                    track=row["track"]
                    row.update(scene=item["scene"],look_count=len(a.looks),reviewed=a.extra_view,
                              top=a.views[0]["top"] if a.views else "",learned=sum(x["applied"] for x in a.records),
                              first_bin=int(any(e["state"]=="SELECT_TARGET" for e in ev)),
                              select_ok=int(any(e["state"]=="ESTIMATE_POSE" for e in ev)),
                              recovery=int(any(x["arrived"] for x in a.looks) and any(e["state"]=="SELECT_TARGET" for e in ev)))
                    rows.append(row)
                    events.extend(ev)
                    for out,log in ((views,a.views),(looks,a.looks),(paths,a.plans)):
                        out.extend(dict(track=track,**x) for x in log)
                base.h.write(f"progress{index}.csv",rows)
    return rows,events,views,looks,paths


if __name__=="__main__":
    base.parallel(worker,("trials","events","views","looks","plans"))
    base.pack()
