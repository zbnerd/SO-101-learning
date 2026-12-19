"""10i. Two bounded jaw corrections. Keep the frozen Diffusion decoder and causal 9n handoff."""
from hashlib import sha256
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase09_adapt_dose import GPU_CARD, ScopedTask, controls, roll
from phase09_grasp_handoff import Stop, policy
from phase10_jaw_spec import BOUND, DECISIONS, JAW_LIMITS, METHODS, SEEDS, method, observe, propose


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bases():
    names = {f"diffusion_{key}_17_43_jaw":key for key in ("scratch","full")}
    weights = {names[name]:w for name,kind,w in controls("dose",names) if kind=="diffusion"}
    assert sorted(weights)==["full","scratch"]
    weights["noise"] = torch.randn(900,8,6,generator=torch.Generator().manual_seed(roll.models.NOISE))
    return weights


def recover(algorithm,path):
    from phase10_residual import ActorCritic
    from phase10_residual_sac import SoftActor
    models = []
    for state in torch.load(path,map_location="cpu",weights_only=True):
        model = (ActorCritic if algorithm=="ppo" else SoftActor)()
        model.load_state_dict(state,strict=True)
        models.append(model.eval())
    assert len(models)==len(SEEDS)
    return models


def load_bundle(expected=None):
    """Use the Kaggle development receipt at test time. Optional pinned SHA256 supplied by the test."""
    path, = policy.INPUT.rglob("jaw_gate.json")
    if expected and digest(path)!=expected:
        raise ValueError("different development gate")
    info = json.loads(path.read_text())
    if info["card"]!=GPU_CARD or info["bound"]!=BOUND or tuple(info["limits"])!=JAW_LIMITS:
        raise ValueError("changed policy")
    bundle = bases()
    bundle["eligible"] = info["eligible"]
    for algo in ("ppo","sac"):
        if not any(k.endswith("_"+algo) for k in info["eligible"]):
            continue
        weight = path.with_name("jaw_"+algo+".pt")
        if digest(weight)!=info["weights"][algo]:
            raise ValueError("different residual weights")
        bundle[algo] = recover(algo,weight)
    return bundle


class JawTask(ScopedTask):
    def __init__(self,args,seed,label,bundle,camera):
        if label not in bundle.get("eligible",METHODS):
            raise ValueError("unqualified jaw policy")
        super().__init__(args,seed,"E",{},camera)
        model,self.algorithm = method(label)
        self.samples,self.history = [],[]
        self.train_actor = False
        self.latent = 0.
        self.actors = bundle[self.algorithm] if self.algorithm else []
        if model!="fsm":
            self.connect("jaw","diffusion",bundle[model],camera,bundle["noise"])
            self.tape = roll.Record(self.t,self)

    def transport(self,plan):
        if self.train_actor:
            raise Stop("segment_end")
        return super().transport(plan)

    @torch.no_grad()
    def decision(self,x):
        from phase10_residual_spec import SIGMA
        pairs = [net(torch.from_numpy(x)) for net in self.actors]
        mu,v = (torch.stack(a).mean() for a in zip(*pairs))
        dist = torch.distributions.Normal(mu,SIGMA)
        z = dist.sample() if self.train_actor else mu
        self.samples.append((x,z.item(),dist.log_prob(z).item(),v.item()))
        self.summary[f"decision_{len(self.samples)}"] = z.item()
        self.latent = z.item()

    def grasp_segment(self,stage,goal,z,count,log):
        if stage!="close" or self.start=="fsm":
            return super().grasp_segment(stage,goal,z,count,log)
        prior = [float(self.t.d.ctrl[self.t.ua[5]])]*3
        original = policy.predict

        @torch.no_grad()
        def residual(*args):
            start = perf_counter()
            base = original(*args)
            pred = perf_counter()
            j = len(self.history)
            try:
                if self.algorithm and j in DECISIONS:
                    q = self.t.d.qpos[self.t.qa].copy()
                    self.decision(observe(q,self.t.tcp(),goal.xy,goal.width,base[5],
                                          self.tape.last_force,j))
                u,delta,peaks = propose(base[5],prior[-3:],j,self.latent)
            except ValueError as err:
                raise Stop("jaw_proposal") from err
            entry = dict(jaw_base=float(base[5]),jaw_delta=delta,jaw_candidate=u,
                         latent=self.latent,jaw_v=peaks[0],jaw_a=peaks[1],jaw_jerk=peaks[2],
                         diffusion_ms=1000*(pred-start),residual_ms=1000*(perf_counter()-pred))
            self.history.append(entry)
            if self.algorithm and np.any(np.array(peaks)>JAW_LIMITS):
                self.summary.update(jaw_rejected=j,jaw_rejected_cmd=u)
                raise Stop("jaw_derivative")
            prior.append(u)
            action = base.astype(float)
            action[5] = u
            return action

        # Only the decoder output changes. The old handoff still previews and approves
        # each candidate and the independent supervisor still checks every substep.
        try:
            with patch.object(policy,"predict",residual):
                return super().grasp_segment(stage,goal,z,count,log)
        finally:
            costs = []
            for row,proposal in zip(self.records,self.history):
                row.update(proposal)
                assert row["jaw_cmd"]==row["jaw_candidate"]
                if row["applied"]:
                    costs.append((row["jaw_delta"]/BOUND)**2)
            self.summary.update(decisions=len(self.samples),residual_cost=float(np.mean(costs)) if costs else 0.)
