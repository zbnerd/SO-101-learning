"""Phase 10d: one bounded decision per lower/close segment of the 9q-g E controller."""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from phase09_range import Stop, identity, fb
from phase09_payload_task import Task, state_hash, arm, old
import phase10_residual_spec as cfg


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(13,16), nn.Tanh(), nn.Linear(16,1))
        self.critic = nn.Sequential(nn.Linear(13,16), nn.Tanh(), nn.Linear(16,1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x):
        return self.actor(x).squeeze(-1), self.critic(x).squeeze(-1)


def load_ppo(path):
    states = torch.load(path,map_location="cpu",weights_only=True)
    models = []
    for d in states:
        net = ActorCritic()
        net.load_state_dict(d)
        models.append(net.eval())
    if len(models)!=len(cfg.SEEDS):
        raise ValueError("incomplete ensemble")
    return models


def optimize(model,opt,paths):
    # Each record ends with its sensor/audit terminal return. gamma=1, lambda=1.
    xs, zs, lp, vs, outcome = zip(*paths)
    x = torch.tensor(np.array(xs),dtype=torch.float32)
    z, logp, v, ret = (torch.tensor(a,dtype=torch.float32) for a in (zs,lp,vs,outcome))
    advantage = ret-v
    adv = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-6)
    for _ in range(cfg.EPOCHS):
        mean, value = model(x)
        # Both bounded maps are monotone. Their Jacobians cancel in the PPO ratio.
        log = torch.distributions.Normal(mean,cfg.SIGMA).log_prob(z)
        ratio = (log-logp).exp()
        clipped = ratio.clamp(1-cfg.EPS,1+cfg.EPS)
        policy = -torch.minimum(ratio*adv,clipped*adv).mean()
        mse = (value-ret).square().mean()
        loss = policy+.5*mse
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite PPO objective")
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        opt.step()
    return dict(actor_loss=policy.item(),value_loss=mse.item(),
                clip_frac=((ratio-1).abs()>cfg.EPS).float().mean().item(),
                decisions=len(paths),target=ret.mean().item())


class ResidualTask(Task):
    def __init__(self,args,seed,kind,models,camera):
        super().__init__(args,seed,kind,models,camera)
        self.partial = False
        self.training = False
        self.samples = []
        self.commands = []
        self.energy = []

    @torch.no_grad()
    def decide(self, obs, close):
        values = [net(torch.from_numpy(obs)) for net in self.models["ppo"]]
        mu, value = [torch.stack(part).mean() for part in zip(*values)]
        dist = torch.distributions.Normal(mu,cfg.SIGMA)
        z = dist.sample() if self.training else mu
        self.samples.append((obs,z.item(),dist.log_prob(z).item(),value.item()))
        return cfg.transform(z.item(),close), mu.item(), value.item()

    def grasp_segment(self,stage,goal,z,count,log):
        if stage not in ("lower","close") or self.variant not in ("R","W"):
            return super().grasp_segment(stage,goal,z,count,log)
        t,p = self.t,self.p
        s = fb.Robot.read(t)
        close = stage=="close"
        prefix = identity(np.array(self.tape.actions))
        stats = self.summary
        stats[stage+"_state"] = state_hash(t)
        stats[stage+"_prefix"] = prefix
        if close:
            self.before_close,self.close_index = prefix,self.tape.steps
            base = arm.closure(p,s.ctrl,goal,"adaptive")
        else:
            jaw = arm.angle_for(p,min(.0394,goal.width+.009))
            base = arm.path(p,s.ctrl,goal,z,jaw,count)
        why = arm.preview(p,s,base,goal,close)
        if why!="clear":
            raise Stop(stage+"_base_"+why)
        tic = perf_counter()
        axis = arm.pose(p,s.q)[1]
        try:
            obs = cfg.observe(s.q,s.tcp,goal.xy,goal.yaw,axis,goal.width,close)
            delta,mu,value = self.decide(obs,close)
            stats[stage+"_ms"] = (perf_counter()-tic)*1000
            stats[stage+"_mu"],stats[stage+"_value"] = mu,value
            stats[stage+"_delta"] = delta
            stats[stage+"_time"] = self.sim
            u = (cfg.soften(base,delta) if close else
                 arm.path(p,s.ctrl,goal,z,jaw,count,bias=.0014+delta))
        except ValueError as err:
            raise Stop(stage+"_proposal") from err
        why = arm.preview(p,s,u,goal,close)
        if why!="clear":
            raise Stop(stage+"_"+why)
        # The original derivative check covers axes 1..5. The jaw must also be
        # no faster, sharper or less smooth than the approved classical command.
        rates = cfg.jaw_rates(s.ctrl,u)
        if np.any(rates>cfg.jaw_rates(s.ctrl,base)+1e-8):
            raise Stop(stage+"_jaw_rate")
        for name,peak,jaw_peak in zip(("v","a","jerk"),arm.rates(s.ctrl,u),rates):
            stats[stage+"_"+name] = peak
            stats[stage+"_jaw_"+name] = jaw_peak
        stats[stage+"_max_rad"] = np.max(abs(u-base))
        self.authorize(u,False)
        frame = self.tape.steps
        self.commands.append((stage,frame,base,u))
        try:
            return old.execute(t,u,stage,log)
        finally:
            if self.tape.steps>frame:
                self.energy.append((delta/(cfg.JAW if close else cfg.BIAS))**2)
                stats["residual_cost"] = float(np.mean(self.energy))

    def transport(self,plan):
        if self.partial:
            raise Stop("segment_end")
        return super().transport(plan)
