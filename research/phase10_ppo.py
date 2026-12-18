"""Pilot. Measure all permitted outcomes, then sample one option per PPO interaction.
The terminal table is deterministic given the fixture, noise seed and action.
There is no lookahead across actions when choosing one, including on Validation.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from phase10_env import ACTIONS, DIM, ObserveEnv, fingerprint, mask
from phase09_range import h
from phase10_reward import Ledger, CONFIG

SEEDS = (43,101,269)
ARMS = ("sparse","dense","potential","curriculum","imitate","time0","time4")
SPLITS = dict(train=(3401000,80),valid=(3402000,24),test=(3403000,40))


def collect(i):
    torch.set_num_threads(1)
    time.sleep(.5*i)
    env = ObserveEnv()
    rows = []
    try:
        for split,(base,n) in SPLITS.items():
            for seed in range(base+i,base+n,4):
                x,info = env.reset(seed=seed)
                digest = env.agent.tape.audit.digest
                initial = env.status
                choices = np.flatnonzero(info["mask"])
                for j,action in enumerate(choices):
                    if j:
                        obs,_ = env.reset(seed=seed)
                        np.testing.assert_allclose(obs,x,atol=1e-6)
                        assert env.agent.tape.audit.digest==digest
                    _,r,term,trunc,log = env.step(action)
                    assert term and not trunc
                    rows.append(dict(split=split,seed=seed,scene=fingerprint(env.scene),
                        initial=digest,status=initial,action=int(action),reward=r,
                        features=json.dumps(x.tolist()),**log))
                if (seed-base)//4%3==0:
                    h.write("progress"+str(i)+".csv",rows)
                    print("options",split,seed,len(rows),flush=True)
    finally:
        env.close()
    return rows


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh())
        self.policy = nn.Linear(32,len(ACTIONS))
        self.value = nn.Linear(32,1)

    def forward(self,x,allowed):
        z = self.body(x)
        return Categorical(logits=self.policy(z).masked_fill(~allowed,-1e9)),self.value(z).squeeze(-1)


def pack(rows,split):
    groups = {}
    for r in rows:
        if r["split"]==split:
            groups.setdefault(r["seed"],{})[r["action"]] = r
    data = [groups[s] for s in sorted(groups)]
    x = np.array([json.loads(next(iter(v.values()))["features"]) for v in data],np.float32)
    allowed = np.array([mask(v) for v in x])
    for ok,d in zip(allowed,data):
        assert set(np.flatnonzero(ok))==d.keys()
    return torch.from_numpy(x),torch.from_numpy(allowed),data


def reward(row,arm):
    opt = {"time0":0,"time4":4}.get(arm,2)
    cfg = {**CONFIG,"costs":{**CONFIG["costs"],"time":opt}}
    ledger = Ledger(arm if arm in ("sparse","dense") else "potential",partial=True,cfg=cfg)
    if row["found"]:
        ledger.step(4)
    if row["success"]:
        ledger.step(6)
    kind = "hazard" if row["hazard"] else "success" if row["success"] else "failure"
    ledger.step(0,kind,dict(time=row["steps"]/1800))
    return ledger.total


def run(train,arm,seed):
    x,allowed,rows = train
    torch.manual_seed(seed)
    agent = Net()
    opt = torch.optim.Adam(agent.parameters(),lr=.004)
    logs = []
    if arm=="imitate":
        # Imitate the fixed top / guarded fusion rule, never best-of-table labels.
        y = torch.where(x[:,19]>0,0,3)
        y[~allowed[:,0]] = 6
        for _ in range(6):
            loss = -agent(x,allowed)[0].log_prob(y).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    for update in range(36):
        hi = (x[:,19]>0) if arm=="curriculum" and update<8 else torch.ones(len(x),dtype=torch.bool)
        batch = torch.multinomial(hi.float(),32,replacement=True)
        with torch.no_grad():
            dist,v = agent(x[batch],allowed[batch])
            acts = dist.sample()
            lp = dist.log_prob(acts)
            cases = [rows[j][int(a)] for j,a in zip(batch.tolist(),acts)]
            returns = torch.tensor([reward(r,arm) for r in cases],dtype=torch.float32)
            adv = returns-v
            adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
        for _ in range(4):
            current,values = agent(x[batch],allowed[batch])
            ratio = (current.log_prob(acts)-lp).exp()
            surrogate = torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))
            loss = -surrogate.mean()+.05*((values-returns)**2).mean()-.02*current.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(),.5)
            opt.step()
        logs.append(dict(arm=arm,seed=seed,update=update,steps=32*(update+1),
                         reward=float(returns.mean()),success=np.mean([r["success"] for r in cases]),
                         loss=loss.item(),entropy=float(dist.entropy().mean())))
    return agent.eval(),logs


def select(model,x,allowed):
    with torch.no_grad():
        d,v = model(x,allowed)
    return d.probs.argmax(-1).tolist(),d.probs.numpy(),v.numpy()


def evaluate(data,split,arm,seed,actions):
    out = []
    for choices,k in zip(data[2],actions,strict=True):
        row = choices[k]
        out.append(dict(split=split,arm=arm,model_seed=seed,seed=row["seed"],action=k,
            home_clear=int(row["status"]=="clear"),found=int(row["found"]),success=int(row["success"]),
            sim_s=row["steps"]/600,reason=row["reason"],hazard=int(row["hazard"]),reward=row["reward"]))
    return out


def controls(train,data):
    x,valid,rows = data
    rng = np.random.default_rng(911)
    actions = {k:[] for k in ("home","fixed_first","random","heuristic","bandit")}
    # Disjoint per-action ridge bandit fitted on train interaction feedback.
    z = train[0].numpy()
    coefs = []
    for k in range(len(ACTIONS)):
        idx = [i for i,d in enumerate(train[2]) if k in d]
        features = z[idx]
        values = [train[2][i][k]["reward"] for i in idx]
        coefs.append(np.linalg.solve(features.T@features+np.eye(DIM),features.T@np.array(values)))
    for obs,options in zip(x.numpy(),valid.numpy()):
        allowed = np.flatnonzero(options)
        actions["home"].append(0 if options[0] else 6)
        actions["fixed_first"].append(0 if obs[19] else 1 if options[1] else 6)
        actions["random"].append(int(rng.choice(allowed)))
        actions["heuristic"].append((0 if obs[19] else 3 if obs[21]>0.1 else 1) if options[0] else 6)
        actions["bandit"].append(int(np.argmax(np.where(options,np.array(coefs)@obs,-np.inf))))
    return actions


if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as pool:
        rows = [r for batch in pool.map(collect,range(4)) for r in batch]
    assert len({r["scene"] for r in rows})==sum(n for _,n in SPLITS.values())
    h.write("options.csv",rows)
    train,valid = pack(rows,"train"),pack(rows,"valid")
    logs,results,weights,ranking = [],[],{},[]
    for arm in ARMS:
        for seed in SEEDS:
            model,history = run(train,arm,seed)
            logs.extend(history)
            acts,_,_ = select(model,*valid[:2])
            val = evaluate(valid,"valid",arm,seed,acts)
            results.extend(val)
            weights[arm,seed] = model
            ranking.append((sum(r["hazard"] for r in val),-sum(r["success"] for r in val),
                            sum(r["sim_s"] for r in val),ARMS.index(arm),seed))
        h.write("learning.csv",logs)
    risk,neg,_,idx,seed = min(ranking)
    assert not risk and neg<0
    arm = ARMS[idx]
    model = weights[arm,seed]
    path = h.OUT/"active.pt"
    torch.save(model.state_dict(),path)
    freeze = dict(arm=arm,seed=seed,validation=-neg,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  splits=SPLITS,seeds=SEEDS,arms=ARMS,steps_per_run=1152)
    (h.OUT/"selection.json").write_text(json.dumps(freeze,indent=2))
    print("frozen",freeze,flush=True)
    test = pack(rows,"test")
    for label,actions in controls(train,test).items():
        results.extend(evaluate(test,"test",label,0,actions))
    results.extend(evaluate(test,"test","ppo",seed,select(model,*test[:2])[0]))
    h.write("decisions.csv",results)
