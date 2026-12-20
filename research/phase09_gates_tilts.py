"""Same diagnosed scenes as pitch-only and T5. Vary only the fallback for a lift IK miss."""
from pathlib import Path
import json
import torch
from unittest.mock import patch
from phase09_gates_chain import approach,climb,fixtures,layout,arm,bins,rig,Classical,solvers,measure,pack,h,parallel
from phase09_gates_ledger import space,ROOT,episode,filehash,Capture,bench


def worker(i):
    torch.set_num_threads(1)
    rows,events,sizes=[],[],[]
    with rig() as args:
        chosen=[x for x in fixtures() if x["reason"]=="approach_ik" or x["seed"] in
                ("3802026","3802027","3803028","3801000","3801001")]
        for x in chosen[i::3]:
            s=int(x["seed"])
            space(ROOT)
            db=episode("tilts",s,x["scene"],"regression","angles")
            db.meta.update(code=filehash(Path(__file__)),chain=filehash(Path("phase09_gates_chain.py")))
            a=Classical(*args,s)
            a.connect("fsm","fsm",None,None,None)
            a.row,a.log={},[]
            a.tape=Capture(args[0],a,db)
            with solvers(db),a.tape.observe(),patch.object(arm,"path",approach),patch.object(bins,"plan",climb):
                trial,ev=measure(a,layout(x),x["group"],"angles")
            m=a.tape.export(trial,ev)
            info=bench(db.dst)
            sizes.append(dict(**info,sha=filehash(db.dst/"manifest.json"),steps=m["physics"],frames=m["frames"]))
            rows.append(trial)
            events.extend(ev)
        if i==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,mode="sensor",tamp=False)))
    return rows,events,sizes


if __name__=="__main__":
    parallel(worker,("trials","events","sizes"))
    pack()
