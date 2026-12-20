"""9v/w. Private CPU closed loops. Simulator labels are added only to finished trials."""
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch

import phase09_gates_ledger as ledger
import phase09_gates_controls as negative
from phase09_expert_pack import pack as seal
from phase09_gates_chain import h,parallel,rig,layout,solvers,measure,pack
from phase09_gates_tilts import record_routes
from phase09_pitch_search import Adaptive
from phase09_gates_probe import cam

JOB=sys.argv[1]
DATA=json.loads(Path("allocation.json").read_text())


def negatives(args,index):
    rows=[]
    t=args[0]
    for j,case in enumerate((*negative.NEG,"absent","no_bin","tiny")):
        for k in range(2):
            if (j*2+k)%3!=index:
                continue
            seed=3986000+10*j+k
            with patch.dict(negative.START,{"narrow":seed}):
                scene=negative.generate("narrow",seed)
            if case=="self_hide":
                scene=negative.replace(scene,dest=(.211,-.048+.002*k,0.))
            negative.make_scene(t,scene,seed,case)
            if case in ("absent","no_bin","tiny"):
                parts=scene.props(cam.scene.prop)
                t.configure(seed,False)
                if case=="tiny":
                    parts.append(cam.scene.prop("second_block",np.array(scene.cube[:2])+[.038,0],2))
                else:
                    parts.pop(int(case=="no_bin"))
                t.place(parts)
            for key in ("A","G"):
                def build(*a):
                    agent=Adaptive(*a)
                    agent.configure(key)
                    return agent
                with patch.object(negative,"Trial",build):
                    rows.append(negative.check(args,seed,"F" if key=="G" else "H",case)|{"policy":key})
    return rows


def run(args,item,key):
    t=args[0]
    seed=int(item["seed"])
    split=item.get("split","test")
    ledger.space(h.OUT/"blocks",100_000_000)
    db=ledger.episode(JOB,seed,item["scene"],split,key)
    agent=Adaptive(*args,seed)
    agent.configure(key)
    agent.tape=ledger.Capture(t,agent,db)
    db.arrays("plans","rng",torch_cpu=torch.get_rng_state().numpy(),numpy_keys=np.random.get_state()[1])
    db.event("event",name="rng",python=ledger.random.getstate(),numpy_position=np.random.get_state()[2:])
    tic=perf_counter()
    with record_routes(db),solvers(db),agent.tape.observe(),ExitStack() as stack:
        agent.hooks(stack)
        row,ev=measure(agent,layout(item),item["group"],key)
    elapsed=perf_counter()-tic
    tape=agent.tape
    records=db.records["plans"]
    calls=[x["data"] for x in records if x["kind"]=="ik"]
    picked=[x for x in agent.angles if x["chosen"] and not x["forecast"]]
    states={e["state"] for e in ev}
    row.update(split=split,scene=item["scene"],level=agent.level,look_count=len(agent.looks),
               first_bin=int("SELECT_TARGET" in states),select_ok=int("ESTIMATE_POSE" in states),
               top=agent.views[0]["top"] if agent.views else "",reviewed=agent.extra_view,
               inference_ms=sum(x[2] for x in tape.detections),search_s=agent.planning,
               calls=len(calls),solver_s=sum(x["s"] for x in calls),
               nodes=sum(x["kind"]=="edge" for x in records),options=len(agent.angles),
               t5=len(agent.choices),session_s=elapsed)
    if tape.steps:
        q=np.array(tape.phys["q"])
        row["margin_rad"]=np.minimum(q-t.lo,t.hi-q)[:,:5].min()
        row["max_force_rate"]=abs(np.diff(tape.phys["pad"],axis=0)).max()*600 if tape.steps>1 else None
    for stage in ("entry","lift"):
        selected=next((x for x in picked if x["stage"]==stage),None)
        row[stage+"_rad"]=selected["delta"] if selected else 0. if key!="B" else None
    for choice in agent.choices:
        if choice["selected"]:
            row["forecast_mm"]=choice.get("margin_mm")
    db.event("evaluation",channel="labels",selected=next((v["rank"] for v in agent.choices if v["selected"]),None),
             complete=row["complete"],grasp=row["gate"] if row["issued"] else None)
    m=tape.export(row,ev,native_only=True)
    dst=h.OUT/"blocks"/db.dst.name
    n=seal(db.dst,dst)
    receipt=dict(track=row["track"],path=str(dst.relative_to(h.OUT)),size=n,
                 manifest=ledger.filehash(db.dst/"manifest.json"),index=ledger.filehash(dst/"index.json"),
                 payload=ledger.filehash(dst/"payload.zst"),samples=m["physics"],states=m["frames"],
                 packets=m["packets"],exact=m["exact"],comparisons=m["comparisons"],total_s=perf_counter()-tic)
    def append(xs):
        return [dict(track=row["track"],**entry) for entry in xs]
    details=append([{k:v for k,v in c.items() if k not in ("seed","wrist","place_options","q","pre","track")}
                    for c in agent.choices])
    return [row],ev,append(agent.angles),append(agent.views),append(agent.looks),details,append(agent.waypoints),[receipt]


def worker(i):
    torch.set_num_threads(1)
    ledger.ROOT=Path("/kaggle/temp/episodes")
    out=[[] for _ in range(8)]
    with rig() as args:
        if i==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB,mujoco=args[0].mj.__version__,
                python=sys.version,numpy=np.__version__,dt=args[0].m.opt.timestep,workers=3,
                allocation=ledger.filehash(Path("allocation.json")),policy=ledger.policy.DEPTH_SHA)))
        veto=negatives(args,i) if JOB=="development" else []
        for item in DATA["jobs"][JOB][i::3]:
            initial=None
            for key in item.get("arms",DATA["labels"]):
                assert JOB=="development" or DATA["eligibility"][key]["pass"]
                result=run(args,item,key)
                row=result[0][0]
                if initial is None:
                    initial=row["initial"]
                assert row["initial"]==initial
                for collected,batch in zip(out,result):
                    collected.extend(batch)
                h.write(f"progress{i}.csv",out[0])
    return (*out,veto)


if __name__=="__main__":
    parallel(worker,("trials","events","angles","views","looks","choices","poses","receipts","veto"))
    pack()
