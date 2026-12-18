"""Paired physical execution. Development eligibility is fixed before independent scoring."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import sleep
import numpy as np
import torch

from phase09_range import rig, h, parallel, measure, Record, read
from phase09_payload_task import Task
from phase09_payload_eval import load, pack, snapshot
from phase10_env import GROUPS, fixture, fingerprint
from phase10_reward import trace, score

PRIOR = json.loads(Path("phase10_regression.json").read_text())
TASKS = dict(reference="ADEGH",imitation="FBI",decisions="PKT",correction="R",hybrid="OQJL",
             attribution="UVX")
if Path("phase10_eligible.txt").exists():
    TASKS["hybrid"] += "R"


def cases(batch,job):
    if batch=="midpoint":
        from phase10_residual_spec import cases as residual_cases
        for group,seed,_ in residual_cases("validation"):
            yield group,seed
        return
    if batch=="routing":
        for j in range(24):
            yield GROUPS[j//2%4],3405000+j
        return
    if batch=="dev":
        for j in range(8):
            yield GROUPS[j//2],3404000+j
        return
    if job=="attribution":
        # Historical failures only. The independent comparison remains sealed.
        for s in sorted(PRIOR["failed"]):
            yield PRIOR["pairs"][str(s)]["group"],s
        return
    for j in range(30):
        for i,g in enumerate(GROUPS):
            yield g,3411000+i*1000+j
    if job in ("decisions","hybrid"):
        for s in sorted(set(PRIOR["failed"])|{3172023,3174000}):
            yield PRIOR["pairs"][str(s)]["group"],s
    if job in ("reference","decisions"):
        for s in (11,23,37,53,71,3144026,3144002,3141017):
            yield "old" if s<100 else "both" if s>=3144000 else "narrow",s


def inputs(job):
    info,models = load(TASKS[job])
    if job=="attribution":
        from phase10_policy import frozen
        info["ppo"],models["ppo"] = frozen()
    if job=="imitation":
        for kind in ("diffusion","bc"):
            models[kind] = read(kind+"_100")[1]
            info[kind] = models[kind][kind][2]["sha256"]
    elif job=="hybrid":
        from phase10_policy import frozen
        info,models = load("F")
        models["diffusion"] = read("diffusion_100")[1]
        info["diffusion"] = models["diffusion"]["diffusion"][2]["sha256"]
        info["ppo"],models["ppo"] = frozen()
        if "R" in TASKS[job]:
            extra,member = inputs("correction")
            assert Path("phase10_eligible.txt").read_text().strip()==extra["ppo"]
            info["residual"],models["residual"] = extra["ppo"],member["ppo"]
    elif job=="decisions":
        from phase10_policy import frozen
        info["ppo"],models["ppo"] = frozen()
        from phase09_adapt_roll import restore
        from phase09_range import policy
        path, = Path("/kaggle/input").rglob("diffusion_mix.pt")
        card = json.loads(path.with_name("pilot.json").read_text())
        sha = "0b503d1ece331fdba2ef14bcd168bd93f330fefc12cf4bf701c6d20721052430"
        assert card["selected"]["diffusion"]["sha256"]==sha
        info["transfer"] = sha
        models["diffusion"] = restore("diffusion",path,sha,card["sim"]["split_sha256"])
        models["noise"] = torch.randn(900,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    elif job=="correction":
        from phase10_residual import load_ppo
        path, = Path("/kaggle/input").rglob("residual.pt")
        info["ppo"] = hashlib.sha256(path.read_bytes()).hexdigest()
        gate = json.loads(path.with_name("residual_gate.json").read_text())
        assert gate["eligible"]=="R" and gate["weights_sha256"]==info["ppo"]
        assert gate["exact_model"] and gate["exact_train"] and not gate["unsafe"]
        models["ppo"] = load_ppo(path)
    return info,models


def make(args,seed,k,models,camera):
    if k=="Z":
        from phase10_residual import ResidualTask, cfg
        class Midpoint(ResidualTask):
            def decide(self,obs,close):
                return cfg.transform(0.,close),0.,0.
        return Midpoint(args,seed,"R",models,camera)
    if k in "BIT":
        a = Task(args,seed,"E",models,camera)
        kind = {"B":"bc","I":"diffusion","T":"diffusion"}[k]
        a.connect("jaw",kind,models[kind],camera,models["noise"])
        a.tape = Record(a.t,a)
        return a
    if k in "PKOQJLUVX":
        from phase10_policy import Learned
        a = Learned(args,seed,k,models,camera)
        if k in "JL":
            kind = "act" if k=="J" else "diffusion"
            a.connect("jaw",kind,models[kind],camera,models["noise"])
            a.tape = Record(a.t,a)
        return a
    if k=="R":
        from phase10_residual import ResidualTask
        return ResidualTask(args,seed,k,dict(ppo=models.get("residual",models["ppo"])),camera)
    return Task(args,seed,k,models,camera)


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.6*index)
    job,batch,methods = sys.argv[1:4]
    info,models = inputs(job) if batch!="midpoint" else ({},{})
    if job=="decisions" and batch!="routing":
        models["routing"] = np.load(h.OUT/"routing.npy")
    rows,events,readings,plans = [],[],[],[]
    with rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for g,s in list(cases(batch,job))[index::3]:
                if batch=="midpoint":
                    from phase10_residual_spec import fixture as make_layout
                    layout = make_layout(g,s)
                else:
                    layout = fixture(g,s)
                for k in methods:
                    if k in "TJLR" and batch=="eval" and s<3411000:
                        continue
                    a = make(args,s,k,models,camera)
                    if batch=="routing":
                        a.bandit_train = True
                    row,ev = measure(a,layout,g,k)
                    if batch=="routing":
                        plans.extend(a.probes)
                        rows.append(row)
                        continue
                    obs = [r for r in a.readings if r["state"]=="OBSERVE"]
                    row.update(scene=fingerprint(layout),home_clear=int(bool(obs) and obs[0]["top"]=="clear"),
                               seen=int(bool(obs) and obs[-1]["why"]=="clear"),moves=len(a.looks),
                               arrivals=sum(r["arrived"] for r in a.looks),
                               learned=sum(r.get("applied",0) for r in a.records),**a.summary)
                    if k in "RZ":
                        row["decisions"] = len(a.samples)
                        row["proposal_frames"] = sum(len(u) for _,_,_,u in a.commands)
                        actual = np.asarray(a.tape.actions).reshape(-1,6)
                        row["residual_steps"] = 0
                        for _,first,base,u in a.commands:
                            sent = actual[first:first+len(u)*20]
                            assert np.array_equal(sent,np.repeat(u,20,axis=0)[:len(sent)])
                            row["residual_steps"] += len(sent)
                    row["reward"] = trace(row)[-1]["total"]
                    row["outcome"] = score(row)
                    row["off_target"] = int("APPROACH" in row["states"].split("|") and not row["selected"])
                    if str(s) in PRIOR["pairs"]:
                        ref = PRIOR["pairs"][str(s)]
                        assert row["initial"]==ref["initial"] and row["scene"]==ref["scene"]
                    rows.append(row)
                    events.extend(ev)
                    readings.extend(dict(track=row["track"],**{k:v for k,v in r.items()
                                      if k!="silhouettes"}) for r in a.readings)
                    plans.extend(dict(track=row["track"],**r) for r in a.plans)
                    if a.scene and batch=="eval" and k in "PKD":
                        np.savez_compressed(h.OUT/(row["track"]+".depth"),**snapshot(a))
                h.write(f"{batch}_progress{index}.csv",rows)
    return rows,events,readings,plans


if __name__=="__main__":
    job = sys.argv[1]
    methods = TASKS[job]
    if job in ("decisions","hybrid","attribution"):
        from phase10_policy import fit, frozen
        from phase10_ppo import run, pack as options
        torch.set_num_threads(1)
        with Path("option_train.csv").open() as f:
            data = list(csv.DictReader(f))
        assert len(data)==432 and all(r["split"]=="train" for r in data)
        for r in data:
            r["action"],r["steps"] = int(r["action"]),int(r["steps"])
            for k in ("found","success","hazard"):
                r[k] = r[k]=="True"
        ppo,_ = run(options(data,"train"),"sparse",43)
        torch.save(ppo.state_dict(),h.OUT/"active.pt")
        print("verified",frozen()[0],flush=True)
    if job=="decisions":
        sys.argv[2:] = ["routing","K"]
        parallel(worker,("routing_trials","unused_events","unused_views","routing_probes"))
        with (h.OUT/"routing_probes.csv").open() as f:
            fit(list(csv.DictReader(f)))
    names = ("trials","events","readings","plans")
    if job in ("hybrid","correction"):
        sys.argv[2:] = ["midpoint","Z"]
        parallel(worker,tuple("midpoint_"+s for s in names))
    sys.argv[2:] = ["dev",methods]
    parallel(worker,tuple("dev_"+s for s in names))
    with (h.OUT/"dev_trials.csv").open() as f:
        pilot = list(csv.DictReader(f))
    assert len(pilot)==8*len(methods)
    eligible = ""
    checks = {}
    for k in methods:
        rows = [r for r in pilot if r["policy"]==k]
        success = sum(int(r["complete"]) for r in rows)
        risks = sum(r["outcome"]=="hazard" or int(r["off_target"]) for r in rows)
        checks[k] = dict(success=success,risks=risks)
        if success and not risks:
            eligible += k
    layouts = list(cases("eval",job))
    freeze = dict(job=job,seconds=30,checks=checks,eligible=eligible,models=inputs(job)[0],
                  assignments=layouts,torch=torch.__version__,numpy=np.__version__,
                  hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in sorted(Path(".").glob("phase10*"))})
    (h.OUT/"freeze.json").write_text(json.dumps(freeze,indent=2))
    print("frozen",freeze["checks"],eligible,flush=True)
    if eligible:
        sys.argv[2:] = ["eval",eligible]
        parallel(worker,names)
    pack()
