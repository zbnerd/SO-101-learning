"""Same diagnosed scenes as pitch-only and T5. Vary only the fallback for a lift IK miss."""
from pathlib import Path
import json
import phase09_carry_plan as carry
import phase09_fsm_home as home
from contextlib import contextmanager
from phase09_gates_ledger import random,np
import torch
from unittest.mock import patch
from phase09_gates_chain import approach,climb,fixtures,layout,arm,bins,rig,Classical,solvers,measure,pack,h,parallel
from phase09_gates_ledger import space,ROOT,episode,filehash,Capture,bench


@contextmanager
def record_routes(db):
    connect=carry.connect
    def probe(start,goal,edge,rng,lo,hi,budget=64):
        root=db.event("motion",solver="RRT-Connect",start=start,goal=goal,
                      budget=budget,rng=rng.bit_generator.state)
        parents={q.tobytes():db.event("node",root,q=q,tree=k) for k,q in enumerate((start,goal))}
        def trace(a,b):
            ok=edge(a,b)
            node=db.event("edge",parents.get(a.tobytes(),root),a=a,b=b,accepted=ok)
            if ok:
                parents.setdefault(b.tobytes(),node)
            return ok
        path=connect(start,goal,trace,rng,lo,hi,budget)
        db.event("event",root,found=path is not None,waypoints=path,termination="found" if path is not None else "budget")
        return path
    with patch.object(carry,"connect",probe),patch.object(home,"connect",probe):
        yield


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
            db.arrays("plans","rng",torch_cpu=torch.get_rng_state().numpy(),numpy_keys=np.random.get_state()[1])
            db.event("event",name="rng",python=random.getstate(),numpy_position=np.random.get_state()[2:])
            with record_routes(db),solvers(db),a.tape.observe(),patch.object(arm,"path",approach),patch.object(bins,"plan",climb):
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
