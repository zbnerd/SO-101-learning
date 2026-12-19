"""10j Kaggle CPU. Three common-prefix paths, with untouched 9q safety and scoring."""
import csv
import json
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch

import phase09_adapt_roll as lib
from phase09_adapt_dose import controls, verify_inputs
from phase09_range import Stop
from phase10_choice import ARMS, METHODS, features, classify, fit, legal
from phase10_reward import trace

OUTPUT = lib.h.OUT
CANDIDATES = {"diffusion_full_17_43_jaw":"transfer","bc_vision_30_43_jaw":"vision"}


def layout(group,seed):
    with patch.dict(lib.old.START,{group:seed}):
        return lib.old.layout(group,seed)


def models():
    weights = {CANDIDATES[n]:(k,w) for n,k,(_,w) in controls("dose",CANDIDATES)}
    assert set(weights)==set(ARMS[1:])
    return weights,torch.randn(900,8,6,generator=torch.Generator().manual_seed(lib.models.NOISE))


def incident(r):
    return any(int(r.get(k) or 0) for k in ("collision","wrong","unexpected","drop","recontact",
                                           "recontacts")) or (
              "APPROACH" in r["states"].split("|") and not int(r["selected"]))


class Choice(lib.Task):
    """Fresh causal history, one boundary. No switching after the first closure command."""
    def equip(self, method, card, bank, camera):
        self.choice, self.card, self.bank, self.renderer = method,card,bank,camera
        self.chosen = False

    def grasp_segment(self,stage,goal,z,count,log):
        if stage=="close" and hasattr(self,"choice"):
            tic = perf_counter()
            if self.chosen or self.c.state!="GRASP" or self.records or len(self.tape.qpos)<8:
                raise Stop("invalid_switch")
            x = features(self,goal)
            if self.choice in ARMS:
                name = self.choice
                p = np.eye(len(ARMS))[ARMS.index(name)]
                if not legal(x,ARMS)[ARMS.index(name)]:
                    raise Stop("ineligible")
            else:
                name,p = classify(x,self.card,self.choice)
                if not name:
                    raise Stop("no_option")
            self.chosen = True
            if name!="expert":
                bank,self.noise = self.bank
                self.start = "jaw"
                self.kind,self.weights = bank[name]
            self.summary.update(choice=name,features=json.dumps(x.tolist()),prob=json.dumps(p.tolist()),
                                selector_ms=1000*(perf_counter()-tic))
        return super().grasp_segment(stage,goal,z,count,log)


def receipt(task,scene,group,name):
    row,events = lib.measure(task,scene,group,name)
    row.update(scene=lib.fingerprint(scene),initial=task.tape.audit.digest,
               learned=sum(r["applied"] for r in task.records),delegated=int(bool(task.records)),
               **task.summary)
    row["incident"] = int(incident(row))
    row["reward"] = trace(row)[-1]["total"]
    steps = [dict(track=row["track"],**s) for s in task.records]
    return row,events,steps


@torch.inference_mode()
def worker(i):
    torch.set_num_threads(1)
    sleep(.6*i)
    bank = models()
    rows,events,steps = [],[],[]
    with lib.rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for subset,base,n in (("train",3621000,18),("validation",3622000,6)):
                for j in range(i,n,3):
                    seed = base+j
                    group = "cube" if j%6>=4 else "narrow"
                    scene = layout(group,seed)
                    for method in ARMS:
                        task = Choice(args,seed,"E",{},camera)
                        task.equip(method,None,bank,camera)
                        r,e,s = receipt(task,scene,group,method)
                        rows.append(dict(r,subset=subset))
                        events.extend(e)
                        steps.extend(s)
                    lib.h.write(f"progress{i}.csv",rows)
    return rows,events,steps


def outcome(pairs,arm):
    return sum(int(pair[arm]["complete"]) for pair in pairs)


def learn():
    with (OUTPUT/"trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    cases = {}
    for r in rows:
        cases.setdefault(r["seed"],{})[r["policy"]] = r
    assert len(cases)==len({r["scene"] for r in rows})==24 and len(rows)==72
    train, val = [],[]
    for pair in cases.values():
        assert set(pair)==set(ARMS)
        for k in ("initial","scene","subset","features","close_prefix","close_state"):
            assert len({r.get(k) for r in pair.values()})==1, k
        (train if pair["expert"]["subset"]=="train" else val).append(pair)
    enabled = [a for a in ARMS if outcome(train,a) and
               all(not int(pair[a]["incident"]) for pair in train)]
    assert "expert" in enabled and len(train)==18 and len(val)==6
    seen = [pair for pair in train if pair["expert"].get("features")]
    xs = np.array([json.loads(pair["expert"]["features"]) for pair in seen])
    y,s = (np.array([[float(p[a][k]) for a in ARMS] for p in seen]) for k in ("reward","complete"))
    results,curves,cards = [],[],[]
    for seed in (43,47,53):
        card,curve = fit(xs,y,s,enabled,seed)
        curves.extend(curve)
        cards.append(card)
        rng = np.random.default_rng(seed)
        for pair in val:
            row = pair["expert"]
            for mode in METHODS:
                name, p = classify(json.loads(row["features"]),card,mode,rng) if row.get("features") else (
                          None,np.zeros(len(ARMS)))
                r = pair[name or "expert"]
                results.append(dict(train_seed=seed,method=mode,seed=r["seed"],arm=name or "not_reached",
                             reward=r["reward"],complete=r["complete"],incident=r["incident"],
                             reason=r["reason"],prob=json.dumps(p.tolist())))
    lib.h.write("curve.csv",curves)
    lib.h.write("validation.csv",results)
    # Freeze the first training seed. The other seeds are sensitivity analyses only.
    test = [r for r in results if r["train_seed"]==43 and r["method"]=="ppo"]
    ok = (sum(int(r["complete"]) for r in test)>0 and not any(int(r["incident"]) for r in test)
          and all(outcome(val,a)>0 and not any(int(p[a]["incident"]) for p in val) for a in enabled))
    doc = dict(cards=cards,eligible=ok,training_contexts=len(xs),trainable=enabled,
               validation={a:outcome(val,a) for a in ARMS},scenes=sorted({r["scene"] for r in rows}))
    (OUTPUT/"choice_gate.json").write_text(json.dumps(doc,indent=2))
    print("PPO",ok,"training",len(xs),"validation",doc["validation"],flush=True)


if __name__=="__main__":
    verify_inputs()
    lib.parallel(worker,("trials","events","steps"))
    learn()
    lib.pack()
