"""Private CPU v3. Fixed-variance scalar SAC with a shared observation and motion gate."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import phase10_residual_run as ppo
from phase10_residual_run import OUT, cfg, h, measure

ALPHA = .2
TAU = .05


class Twin(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(14,16),nn.Tanh(),nn.Linear(16,1))
                                   for _ in range(2))

    def forward(self,x,a):
        pair = torch.cat((x,a.unsqueeze(-1)),dim=-1)
        return torch.stack([head(pair).squeeze(-1) for head in self.heads])


class SoftActor(nn.Module):
    def __init__(self):
        super().__init__()
        # Consume the exact same initialization draws as the former actor and critic.
        self.actor = ppo.ActorCritic().actor
        with torch.random.fork_rng(devices=[]):
            self.q = Twin()

    def forward(self,x):
        mu = self.actor(x).squeeze(-1)
        return mu,self.q(x,mu.tanh()).amin(0)

    def sample(self,x):
        dist = torch.distributions.Normal(self.actor(x).squeeze(-1),cfg.SIGMA)
        z = dist.rsample()
        # log(1-tanh² z), computed without catastrophic cancellation.
        logp = dist.log_prob(z)-2*(math.log(2)-z-F.softplus(-2*z))
        return z.tanh(),logp


def transitions(samples,score):
    """Do not connect a terminal step to a different episode or invent unissued actions."""
    for i,(x,z,_,_) in enumerate(samples):
        done = i+1==len(samples)
        yield x, np.tanh(z), score if done else 0., x if done else samples[i+1][0], done


def update(opt,network,loss):
    if not torch.isfinite(loss):
        raise ValueError("SAC loss is not finite")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(),.5,error_if_nonfinite=True)
    opt.step()


def optimize(net,target,actor_opt,q_opt,memory,budget,seed):
    # Draws for replay and target/actor actions must not perturb real exploration noise.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        scores = []
        for _ in range(cfg.EPOCHS):
            subset = torch.randperm(len(memory))[:budget].tolist()
            x,a,r,y,done = (torch.tensor(np.array(v),dtype=torch.float32)
                            for v in zip(*(memory[i] for i in subset)))
            with torch.no_grad():
                future,logp = net.sample(y)
                goal = r+(1-done)*(target(y,future).amin(0)-ALPHA*logp)
            critic = (net.q(x,a)-goal[None]).square().mean()
            update(q_opt,net.q,critic)
            net.q.requires_grad_(False)
            action,logp = net.sample(x)
            policy = (ALPHA*logp-net.q(x,action).amin(0)).mean()
            update(actor_opt,net.actor,policy)
            net.q.requires_grad_(True)
            with torch.no_grad():
                for q,t in zip(net.q.parameters(),target.parameters()):
                    t.lerp_(q,TAU)
                scores.append([policy.item(),critic.item(),goal.mean().item(),-logp.mean().item()])
    return dict(zip(("actor_loss","critic_loss","target","entropy"),
                    np.mean(scores,0).tolist()))


def episode(args,split,case,nets,replica=""):
    # S uses exactly the R residual action and trajectory guards. Label the saved
    # record separately so that replay and proposal filenames cannot collide.
    def label(robot,layout,group,method):
        assert method=="R"+str(replica)
        return measure(robot,layout,group,"S"+str(replica))

    with patch.object(ppo,"measure",label):
        return ppo.run(args,split,case,"R",dict(ppo=nets),replica)


def train(index):
    torch.set_num_threads(1)
    sleep(.65*index)
    seed = cfg.SEEDS[index]
    rows,updates,memory = [],[],[]
    with ppo.rig() as args:
        train_set = list(cfg.cases("train"))
        torch.manual_seed(seed)
        net = SoftActor()
        target = deepcopy(net.q).requires_grad_(False)
        actor_opt = torch.optim.Adam(net.actor.parameters(),lr=cfg.LR)
        q_opt = torch.optim.Adam(net.q.parameters(),lr=cfg.LR)
        for offset in range(0,len(train_set),cfg.BATCH):
            before = len(memory)
            batch = offset//cfg.BATCH
            for case in train_set[offset:offset+cfg.BATCH]:
                a,row,_ = episode(args,"train",case,[net],index)
                score,delay,cost = cfg.partial_score(row,0.)
                row.update(replica=seed,batch=batch,force_weight=0.,
                           score=score,time_cost=delay,force_cost=cost)
                rows.append(row)
                memory.extend(transitions(a.samples,score))
                h.write(f"sac_progress_{index}.csv",rows)
            n = len(memory)-before
            results = optimize(net,target,actor_opt,q_opt,memory,n,seed*100+batch) if n else {}
            updates.append(dict(replica=seed,batch=batch,decisions=n,replay=len(memory),**results))
            print("SAC",index,batch,n,results,flush=True)
            replay = [torch.tensor(np.array(v)) for v in zip(*memory)]
            torch.save(dict(net=net.state_dict(),target=target.state_dict(),replay=replay,
                            actor=actor_opt.state_dict(),q=q_opt.state_dict(),rng=torch.get_rng_state()),
                       OUT/f"checkpoint_S_{index}_{batch}.pt")
        torch.save(net.state_dict(),OUT/f"S_{index}.pt")
    return rows,updates


def restore(path):
    members = []
    for state in torch.load(path,map_location="cpu",weights_only=True):
        net = SoftActor()
        net.load_state_dict(state)
        members.append(net.eval())
    assert len(members)==len(cfg.SEEDS)
    return members


def validation(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    rows,events = [],[]
    models = restore(OUT/"S.pt")
    with ppo.rig() as args:
        for item in list(cfg.cases("validation"))[index::3]:
            _,row,ev = episode(args,"validation",item,models)
            rows.append(row)
            events.extend(ev)
            h.write(f"sac_validation_{index}.csv",rows)
    return rows,events


def preserve():
    # Reproduce the existing upstream files, including the original safety receipt.
    # These hashes attest only to v2 PPO. SAC has no independent safety qualification.
    expected = json.loads(Path("residual_v1.json").read_text())
    receipt = json.loads(Path("v2_receipt.json").read_text())
    assert receipt["eligible"]=="R" and receipt["unsafe"]==0 and receipt["exact_model"]
    assert all(sha256(Path(f).read_bytes()).hexdigest()==h for f,h in expected["code"].items())
    ppo.parallel(ppo.train,("train","updates"))
    tracks = {r["track"]:r["sha256"] for r in ppo.read("train.csv")}
    assert tracks==expected["tracks"] and len(tracks)==receipt["matched"]==144
    torch.save([torch.load(OUT/f"R_{i}.pt",map_location="cpu",weights_only=True)
                for i in range(len(cfg.SEEDS))],OUT/"R.pt")
    key = sha256((OUT/"R.pt").read_bytes()).hexdigest()
    assert key==receipt["weights_sha256"]==expected["weights_sha256"]
    payload = json.dumps(receipt,indent=2).encode()
    assert sha256(payload).hexdigest()==expected["receipt"]
    shutil.copyfile(OUT/"R.pt",OUT/"residual.pt")
    (OUT/"residual_gate.json").write_bytes(payload)
    print("preserved",key,len(tracks),flush=True)
    return tracks


def main():
    start = perf_counter()
    tracks = preserve()
    launched = perf_counter()
    ppo.parallel(train,("sac_train","sac_updates"))
    fitting = perf_counter()-launched
    records = ppo.read("sac_train.csv")
    paired = [r for r in records if int(r["batch"])==0]
    assert len(paired)==cfg.BATCH*len(cfg.SEEDS)
    match_count = sum(tracks[r["track"].replace("_S","_R")]==r["sha256"] for r in paired)
    assert len(records)==72
    torch.save([torch.load(OUT/f"S_{i}.pt",map_location="cpu",weights_only=True)
                for i in range(len(cfg.SEEDS))],OUT/"S.pt")
    training_ok = not any(cfg.incident(r) or int(r.get("recontacts") or 0) for r in records)
    check = dict(alpha=ALPHA,tau=TAU,sigma=cfg.SIGMA,fit_s=fitting,ppo_repeat_s=launched-start,
                 train_records=len(records),first_matches=match_count,validated=False,
                 sac_sha256=sha256((OUT/"S.pt").read_bytes()).hexdigest(),safety_audit=False,
                 decisions=sum(int(r["decisions"]) for r in records))
    if training_ok and match_count==len(paired):
        ppo.parallel(validation,("sac_validation","sac_events"))
        rows = ppo.read("sac_validation.csv")
        assert len(rows)==6
        check.update(validated=True,pilot_clear=cfg.eligible(rows),
                     complete=sum(int(r["complete"]) for r in rows),
                     strict=sum(int(r["strict_complete"]) for r in rows))
    print("pilot",check,flush=True)
    ppo.pack()
    shutil.make_archive(str(OUT/"proposals"),"zip",OUT/"pairs")
    shutil.move(OUT/"pairs",Path("/kaggle/temp")/"proposal_pairs")
    check["elapsed"] = perf_counter()-start
    (OUT/"sac_protocol.json").write_text(json.dumps(check,indent=2))


if __name__=="__main__":
    main()
