"""Private CPU, single cube only, 600 Hz monitor, 30 Hz commands, two PPO decisions."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter, sleep

import numpy as np
import torch

from phase09_payload_eval import load, pack
from phase09_payload_protocol import fingerprint
from phase09_range import rig, measure, h, parallel
from phase09_fsm_fault import evaluate
from phase10_residual import ResidualTask, ActorCritic, optimize, load_ppo, cfg
from phase10_reward import trace as rewards, score as terminal, Ledger

OUT = h.OUT
MODES = {"R":cfg.WEIGHTS[0], "W":cfg.WEIGHTS[1]}


def trace(a, row):
    if not a.commands:
        return
    outputs = {}
    actual = np.array(a.tape.actions).reshape(-1,6)
    for stage, i, base, proposed in a.commands:
        sent = actual[i:i+20*len(proposed)]
        assert np.array_equal(sent,np.repeat(proposed,20,axis=0)[:len(sent)])
        outputs[stage+"_base"] = base
        outputs[stage+"_proposal"] = proposed
        row[stage+"_applied"] = len(sent)
        row[stage+"_rms"] = np.sqrt(np.mean((proposed-base)**2))
    directory = OUT/"pairs"
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/(row["track"]+".npz"),**outputs)


def run(args, split, case, kind, models, replica=""):
    group,seed,event = case
    scene = cfg.fixture(group,seed)
    a = ResidualTask(args,seed,kind,models,None)
    a.training = a.partial = split=="train"
    a.fault = a.rec["fault"] = event
    row,ev = measure(a,scene,group,kind+str(replica))
    row.update(split=split,scene=fingerprint(scene),decisions=len(a.samples),
               fault=event,triggered=int(a.fired),overload=int("overload" in a.rec["reason"]),
               **a.summary)
    trace(a,row)
    if event!="none":
        score = dict(a.rec)
        evaluate(a,score)
        row.update({k:score[k] for k in ("attempted","unsafe","outcome","pass_case",
                                         "since_entry","source")})
        row["expected_stop"] = int(score["pass_case"] and score["policy"]=="inhibit")
        row["unsafe_dispatch"] = score["unsafe"]
    if not a.partial:
        outcome = terminal(row, hazard_control=True)
        row["reward_label"] = outcome
        if outcome in ("success","strict","failure"):
            row["reward"] = rewards(row)[-1]["total"]
        else:
            row["reward"] = Ledger().step(0,outcome)["total"]
    return a,row,ev


def train(index):
    torch.set_num_threads(1)
    sleep(index*.65)
    seed = cfg.SEEDS[index]
    rows,updates = [],[]
    with rig() as args:
        if not index:
            details = dict(mujoco=args[0].mj.__version__,numpy=np.__version__,torch=torch.__version__,
                dt=args[0].m.opt.timestep,python=platform.python_version(),workers=3,
                setup={k:v for k,v in vars(cfg).items() if k.isupper()},checkpoint=load("G")[0])
            (OUT/"runtime.json").write_text(json.dumps(details,indent=2))
        train_set = list(cfg.cases("train"))
        for kind,weight in MODES.items():
            torch.manual_seed(seed)
            net = ActorCritic()
            opt = torch.optim.Adam(net.parameters(),lr=cfg.LR)
            for offset in range(0,len(train_set),cfg.BATCH):
                paths = []
                batch = offset//cfg.BATCH
                for case in train_set[offset:offset+cfg.BATCH]:
                    a,row,_ = run(args,"train",case,kind,dict(ppo=[net]),index)
                    score,delay,cost = cfg.partial_score(row,weight)
                    row.update(replica=seed,batch=batch,force_weight=weight,
                               score=score,time_cost=delay,force_cost=cost)
                    rows.append(row)
                    paths.extend((*item,score) for item in a.samples)
                    h.write(f"log{index}.csv",rows)
                result = optimize(net,opt,paths) if paths else dict(decisions=0)
                updates.append(dict(replica=seed,batch=batch,weight=weight,**result))
                print("PPO",kind,seed,batch,result,flush=True)
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),
                           OUT/f"checkpoint_{kind}_{index}_{batch}.pt")
            torch.save(net.state_dict(),OUT/f"{kind}_{index}.pt")
    return rows,updates


def paired(index, split):
    torch.set_num_threads(1)
    sleep(index*.55)
    rows,events = [],[]
    _,models = load("G")
    if split=="validation":
        modes = "EGRW"
        groups = {k:load_ppo(OUT/(k+".pt")) for k in MODES}
    elif split=="fault":
        modes = "ER" if (OUT/"residual.pt").exists() else "E"
    else:
        modes = json.loads((OUT/"freeze.json").read_text())["eligible"]
    if split!="validation":
        groups = {"R":load_ppo(OUT/"residual.pt")} if "R" in modes else {}
    jobs = list(cfg.cases(split))[index::3]
    # No friction leakage between the physical change and interface faults.
    for changed in (False,True):
        sub = [case for case in jobs if (case[-1]=="friction")==changed]
        if not sub:
            continue
        with rig() as args:
            for case in sub:
                for kind in modes:
                    _,row,ev = run(args,split,case,kind,dict(models,ppo=groups.get(kind)))
                    rows.append(row)
                    events.extend(ev)
                    h.write(f"{split}_{index}.csv",rows)
    return rows,events


def validation(i):
    return paired(i,"validation")


def fault(i):
    return paired(i,"fault")


def test(i):
    return paired(i,"test")


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def choose():
    rows = read("validation.csv")
    ranks = {}
    for k in "EGRW":
        subset = [r for r in rows if r["policy"]==k]
        assert len(subset)==len(list(cfg.cases("validation")))
        if cfg.eligible(subset):
            ranks[k] = [sum(int(r[name]) for r in subset)
                        for name in ("complete","strict_complete","hold")]
            ranks[k].append(-float(np.mean([float(r["peak_pad_n"]) for r in subset])))
    winner = max((k for k in MODES if k in ranks),key=ranks.get,default=None) if "E" in ranks else None
    if winner:
        shutil.copyfile(OUT/(winner+".pt"),OUT/"residual.pt")
    print("validation",winner,ranks,flush=True)
    return winner,ranks


def freeze(winner,ranks):
    eligible = "".join(k for k in "EG" if k in ranks and "E" in ranks)
    faults = [r for r in read("fault.csv") if r["policy"]=="R"]
    unsafe = sum(int(r["unsafe"]) for r in faults)
    if winner and faults and not unsafe and not any(cfg.incident(r) for r in faults):
        eligible += "R"
    snapshot = dict(eligible=eligible,winner=winner,validation=ranks,
                    unsafe_faults=unsafe,tests=list(cfg.cases("test")),
                    sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in
                    [*sorted(Path(".").glob("phase10_residual*.py")),*sorted(OUT.glob("*.pt"))]})
    (OUT/"freeze.json").write_text(json.dumps(snapshot,indent=2))
    print("frozen",eligible,flush=True)
    return eligible


def main():
    tic = perf_counter()
    all_seen = [cfg.fixture(g,s) for split in cfg.START for g,s,_ in cfg.cases(split)]
    assert len({fingerprint(z) for z in all_seen})==len(all_seen)
    parallel(train,("train","updates"))
    for k in MODES:
        state = [torch.load(OUT/f"{k}_{i}.pt",map_location="cpu",weights_only=True)
                 for i in range(len(cfg.SEEDS))]
        torch.save(state,OUT/(k+".pt"))
    parallel(validation,("validation","validation_events"))
    winner,ranks = choose()
    parallel(fault,("fault","fault_events"))
    if freeze(winner,ranks):
        parallel(test,("trials","events"))
    pack()
    shutil.make_archive(str(OUT/"proposals"),"zip",OUT/"pairs")
    # Leave the unmodified base, proposal, and actual sequence in the archives.
    shutil.move(OUT/"pairs",Path("/kaggle/temp")/"proposal_pairs")
    (OUT/"elapsed.json").write_text(json.dumps(dict(seconds=perf_counter()-tic)))


if __name__=="__main__":
    main()
