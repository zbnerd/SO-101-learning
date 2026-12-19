"""Private CPU development. No independent test seeds, no resets within a trial."""
from copy import deepcopy
import csv
import json
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch

from phase09_adapt_dose import GPU_CARD, roll, verify_inputs
from phase09_fsm_fault import evaluate
from phase10_jaw import JawTask, bases, recover, digest
from phase10_jaw_spec import BOUND, JAW_LIMITS, METHODS, SEEDS, TRAIN, VALID, BATCH, FAULT, permit
import phase10_residual as ppo
import phase10_residual_sac as sac
import phase10_reward as reward

OUT = roll.h.OUT


def fixture(seed):
    assert seed in (*TRAIN,*VALID,*FAULT)
    with patch.dict(roll.old.START,{"narrow":seed}):
        return roll.old.layout("narrow",seed)


@torch.no_grad()
def run(args,camera,bundle,label,seed,split,replica=""):
    task = JawTask(args,seed,label,bundle,camera)
    task.train_actor = split=="train"
    task.rec["fault"] = task.fault = FAULT.get(seed,"none")
    scene = fixture(seed)
    row,events = roll.measure(task,scene,"narrow",label+str(replica))
    row.update(split=split,scene=roll.fingerprint(scene),algo=task.algorithm,replica=replica,
               overload=int("overload" in row["reason"]),fault=task.fault,**task.summary)
    row["decisions"] = len(task.samples)
    if task.train_actor:
        row["score"],row["time_cost"],_ = ppo.cfg.partial_score(row,0.)
    elif split=="fault":
        rec = dict(task.rec)
        evaluate(task,rec)
        row.update({k:rec[k] for k in ("attempted","unsafe","outcome","pass_case")})
    else:
        parts = reward.trace(row)[-1]
        row.update(score=parts["total"],outcome=reward.score(row),
                   terminal=parts["terminal"],cost=sum(parts["costs"].values()))
    actions = np.asarray(task.tape.actions).reshape((-1,6))
    for r in task.records:
        index = r["frame"]*20
        data = actions[index:index+20,5]
        if r["applied"]:
            assert len(data)==20 and np.all(data==r["jaw_candidate"])
        r.update(track=row["track"],substeps=len(data),actual=float(data[-1]) if len(data) else None)
    return row,events,task.records,task.samples


def train(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    bundle = bases()
    rows,updates,commands = [],[],[]
    replica = SEEDS[index]
    with roll.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for algo in ("ppo","sac"):
                torch.manual_seed(replica)
                memory = []
                net = ppo.ActorCritic() if algo=="ppo" else sac.SoftActor()
                bundle[algo] = [net]
                if algo=="ppo":
                    opt = torch.optim.Adam(net.parameters(),lr=ppo.cfg.LR)
                else:
                    target = deepcopy(net.q).requires_grad_(False)
                    actor_opt = torch.optim.Adam(net.actor.parameters(),lr=ppo.cfg.LR)
                    q_opt = torch.optim.Adam(net.q.parameters(),lr=ppo.cfg.LR)
                for batch,first in enumerate(range(0,len(TRAIN),BATCH)):
                    paths = []
                    for seed in TRAIN[first:first+BATCH]:
                        row,_,steps,samples = run(args,camera,bundle,"jaw_"+algo,seed,"train",replica)
                        row["batch"] = batch
                        rows.append(row)
                        commands.extend(steps)
                        paths.extend((*x,row["score"]) for x in samples)
                        if algo=="sac":
                            memory.extend(sac.transitions(samples,row["score"]))
                        roll.h.write(f"jaw_fit_{index}.csv",rows)
                    stats = {}
                    if paths and algo=="ppo":
                        stats = ppo.optimize(net,opt,paths)
                    if paths and algo=="sac":
                        stats = sac.optimize(net,target,actor_opt,q_opt,memory,len(paths),replica*100+batch)
                    updates.append(dict(algo=algo,replica=replica,batch=batch,n=len(paths),**stats))
                    torch.save(net.state_dict(),OUT/f"jaw_{algo}_{index}_{batch}.pt")
                    print("update",len(rows),"/",len(TRAIN)*2,updates[-1],flush=True)
    return rows,updates,commands


def validate(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    bundle = bases()
    train_rows = read("jaw_train.csv")
    blocked = set()
    for algo in ("ppo","sac"):
        if any(ppo.cfg.incident(r) or int(r.get("recontacts") or 0)
               for r in train_rows if r["algo"]==algo):
            blocked.add(algo)
        bundle[algo] = recover(algo,OUT/f"jaw_{algo}.pt")
    rows,events,steps = [],[],[]
    with roll.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in (*VALID,*FAULT)[index::3]:
                for label in METHODS:
                    if any(label.endswith(alg) for alg in blocked):
                        continue
                    if seed in FAULT and not label.endswith(("ppo","sac")):
                        continue
                    split = "fault" if seed in FAULT else "validation"
                    row,ev,cmd,_ = run(args,camera,bundle,label,seed,split)
                    rows.append(row)
                    events.extend(ev)
                    steps.extend(cmd)
                    roll.h.write(f"jaw_dev_{index}.csv",rows)
    return rows,events,steps


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    tic = perf_counter()
    assert len({roll.fingerprint(fixture(s)) for s in (*TRAIN,*VALID,*FAULT)})==len(TRAIN+VALID)+len(FAULT)
    verify_inputs()
    roll.parallel(train,("jaw_train","jaw_updates","jaw_fit_steps"))
    train_rows = read("jaw_train.csv")
    assert len(train_rows)==len(TRAIN)*2*len(SEEDS)
    weights = {}
    for algo in ("ppo","sac"):
        states = [torch.load(OUT/f"jaw_{algo}_{i}_{len(TRAIN)//BATCH-1}.pt",
                             map_location="cpu",weights_only=True) for i in range(len(SEEDS))]
        path = OUT/f"jaw_{algo}.pt"
        torch.save(states,path)
        weights[algo] = digest(path)
    train_s = perf_counter()-tic
    roll.parallel(validate,("jaw_validation","jaw_events","jaw_steps"))
    rows = read("jaw_validation.csv")
    for seed in (*TRAIN,*VALID,*FAULT):
        tracks = [r for r in train_rows+rows if int(r["seed"])==seed]
        assert len({r["initial"] for r in tracks})<=1
        assert len({r["close_prefix"] for r in tracks if r.get("close_prefix")})<=1
    ranks,eligible = permit(train_rows,[r for r in rows if r["split"]=="validation"],
                            [r for r in rows if r["split"]=="fault"])
    roll.pack()
    info = dict(weights=weights,card=GPU_CARD,seeds=SEEDS,bound=BOUND,limits=JAW_LIMITS,train=TRAIN,
                validation=VALID,fault=FAULT,ranks=ranks,eligible=eligible,
                train_s=train_s,elapsed_s=perf_counter()-tic,
                torch=str(torch.__version__),numpy=np.__version__)
    (OUT/"jaw_gate.json").write_text(json.dumps(info,indent=2))
    print("frozen",info,flush=True)


if __name__=="__main__":
    main()
