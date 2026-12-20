"""H is exactly the classical controller with the same calibration interlock as B-G."""
import json
from pathlib import Path

import torch
from phase09_gates_controls import check,NEG,make_scene,generate,START,patch,replace
from phase09_gates_control import Trial
from phase09_gates_probe import h,layout,rig,parallel
from phase09_pair_roll import measure,pack,Record


def worker(idx):
    torch.set_num_threads(1)
    jobs=json.loads(Path("development.json").read_text())["jobs"]["development"]
    veto,rows,events=[],[],[]
    with rig() as args:
        t=args[0]
        for i,case in enumerate(NEG):
            for j in range(4):
                if (i*4+j)%3!=idx:
                    continue
                s=3940000+100*i+j
                with patch.dict(START,{"narrow":s}):
                    scene=generate("narrow",s)
                if case=="self_hide":
                    scene=replace(scene,dest=(.211,-.048+.002*j,0.))
                make_scene(t,scene,s,case)
                veto.append(check(args,s,"H",case))
        for item in jobs[idx::3]:
            s=item["seed"]
            a=Trial(*args,s)
            a.label="H"
            a.connect("fsm","fsm",None,None,None)
            a.tape=Record(t,a)
            a.boundaries={}
            a.row,a.log,a.extra,a.modes={},[],[],[]
            row,ev=measure(a,layout(item),item["group"],"H")
            rows.append(dict(row,scene=item["scene"]))
            events.extend(ev)
        if not idx:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,label="H")))
    return veto,rows,events


if __name__=="__main__":
    parallel(worker,("veto","trials","events"))
    pack()
