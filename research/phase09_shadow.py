"""Teacher-forced withdrawal on development scenes. No learned command is applied."""
from copy import copy
from time import perf_counter,sleep
import json
import numpy as np
import torch
from phase09_compare import KINDS, SPLITS, LIMIT, Task, arm, h, rig, parallel
import phase09_policy as policy


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.8*index)
    start,n=SPLITS["check"]
    card,=policy.INPUT.rglob("policy.json")
    assert policy.digest(card)==policy.POLICY
    w={k:policy.load(k,json.loads(card.read_text())) for k in KINDS}
    rows,summary=[],[]
    with rig() as inputs:
        import lerobot_calibration as cal
        t=inputs[0]
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            for seed in range(start+index,start+n,3):
                rec,tape=Task(*inputs,seed).perform(home=True)
                steps=[i for i,f in enumerate(tape.frames) if f["fsm"]=="RETRACT"]
                if not steps:
                    summary.append(dict(seed=seed,policy="none",reason=rec["reason"],frames=0))
                    continue
                assert steps[0]>8 and np.all(np.diff(steps)==1)
                state=copy(t.d)
                q=np.array(tape.qpos)
                u=np.array(tape.actions).reshape(-1,20,6)[:,-1]
                native=np.array([policy.replay.from_angles(cal,x) for x in q[:,t.qa]],np.float32)
                noise=torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
                for i in steps:
                    state.time=tape.frames[i]["time"]
                    state.qpos[:]=q[i]
                    t.mj.mj_forward(t.m,state)
                    before=perf_counter()
                    rgb=policy.observe(t.mj,renderer,t.opts,state)
                    camera=(perf_counter()-before)*1000
                    history=native[i-np.arange(9)]
                    for kind in KINDS:
                        before=perf_counter()
                        prediction=policy.predict(kind,w,history,rgb,noise[i:i+1],0.)
                        elapsed=1000*(perf_counter()-before)
                        command=policy.replay.to_angles(cal,[prediction])[0]
                        for k,v in [(kind,command)]+([("persistence",q[i,t.qa])] if kind==KINDS[0] else []):
                            rows.append(dict(seed=seed,frame=i,policy=k,camera_ms=camera,
                               predict_ms=elapsed if k==kind else None,
                               mse_rad2=np.mean((v-u[i])**2),jaw_rad=abs(v[5]-u[i,5]),
                               outside=int(np.any((v<t.lo)|(v>t.hi))),
                               too_fast=int(np.max(abs(v[:5]-u[i-1,:5]))*30>arm.MAX_RATE[0])))
                for kind in (*KINDS,"persistence"):
                    block=[x for x in rows if x["seed"]==seed and x["policy"]==kind]
                    summary.append(dict(seed=seed,policy=kind,reason=rec["end"],frames=len(block),
                        rmse_rad=np.sqrt(np.mean([x["mse_rad2"] for x in block])),
                        range_count=sum(x["outside"] for x in block),
                        rate_count=sum(x["too_fast"] for x in block),
                        camera_ms=sum(x["camera_ms"] for x in block),
                        predict_ms=sum(x["predict_ms"] for x in block) if kind!="persistence" else None,
                        guard_ms=rec["guard_ms"]))
    return summary,rows


if __name__=="__main__":
    parallel(worker,("shadow","shadow_frames"))
