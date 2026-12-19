"""10j. Single guarded switch at GRASP. No oracle, seed, filename or audit in inference."""
import numpy as np

ARMS = ("expert", "transfer", "vision")
METHODS = ("fixed", "best", "rule", "uniform", "supervised", "bandit", "ppo")
FIELDS = ("x", "y", "yaw_sin", "yaw_cos", "width", "dx", "dy", "z", "roll", "opening",
          "velocity", "bin_x", "bin_y", "square", "confidence", "time_left")


def features(task, goal):
    t = task.t
    q = t.d.qpos[t.qa]
    tcp = t.tcp()
    view = next(r for r in reversed(task.readings) if r.get("name"))
    return np.asarray([*goal.xy, np.sin(goal.yaw), np.cos(goal.yaw), goal.width,
                       *(tcp[:2]-goal.xy), tcp[2], q[4], q[5], np.linalg.norm(t.d.qvel[t.va]),
                       view["x"], view["y"], float(view["name"]=="square_bin"),
                       view["conf"], 30-task.tape.steps/600], dtype=float)


def legal(x, enabled):
    if np.shape(x)!=(len(FIELDS),) or not np.all(np.isfinite(x)) or x[-1]<=0:
        return np.zeros(len(ARMS), bool)
    return np.array([a in enabled and (i==0 or (x[4]>0 and x[-1]>50/30 and
                      np.linalg.norm(x[5:7])<.005 and x[-2]>0)) for i,a in enumerate(ARMS)])


def classify(x, card, mode, rng=None):
    valid = legal(x, card["enabled"])
    if not valid.any():
        return None, np.zeros(len(ARMS))
    norm = ((np.asarray(x)-card["mean"])/card["std"]).clip(-4, 4)
    if mode=="uniform":
        p = valid/valid.sum()
        return ARMS[rng.choice(len(p),p=p)], p
    if mode=="rule":
        # Prefer the classical nominal closing motion if the measured patch is centred.
        score = [1, float(np.linalg.norm(x[5:7])>.002 and x[-2]>.90)*2, 0]
    elif mode=="fixed":
        score = [3,2,1]
    elif mode=="best":
        score = card["best"]
    elif mode in ("bandit","supervised"):
        score = np.r_[norm,1.] @ card[mode]
    elif mode=="ppo":
        a,b,c,d = (np.array(v) for v in card[mode])
        score = np.tanh(norm@a.T+b)@c.T+d
    else:
        raise ValueError(mode)
    score = np.where(valid, score, -np.inf)
    if not np.isfinite(score[valid]).all():
        raise ValueError("nonfinite selection")
    p = np.exp(score-score.max())
    return ARMS[np.argmax(p)], p/p.sum()


def fit(xs, returns, successes, enabled, seed):
    """Matched one-decision contextual trials. PPO observes only the chosen terminal return."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mask = np.stack([legal(x, enabled) for x in xs])
    if not mask.any(1).all():
        raise ValueError("no feasible option")
    mu, sd = xs.mean(0), xs.std(0).clip(.0001)
    X = np.clip((xs-mu)/sd,-4,4)
    Y = returns/100
    design = np.c_[X,np.ones(len(X))]
    def ridge(idx, labels):
        a = design[idx]
        return np.linalg.solve(a.T@a+3*np.eye(a.shape[1]),a.T@labels[idx])
    w = np.stack([ridge(m,y) for m,y in zip(mask.T, successes.T)],1)
    actions = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
    bandit = np.stack([ridge(actions==j,y) for j,y in enumerate(Y.T)],1)
    actor = nn.Sequential(nn.Linear(X.shape[1],16),nn.Tanh(),nn.Linear(16,Y.shape[1]))
    critic = nn.Linear(X.shape[1],1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()],lr=.003)
    X, Y, mask = torch.Tensor(X), torch.Tensor(Y), torch.as_tensor(mask)
    log = []
    for epoch in range(40):
        ix = torch.randint(len(X),(32,))
        inputs = X[ix]
        def distribution():
            return torch.distributions.Categorical(logits=actor(inputs).masked_fill(~mask[ix],-torch.inf))
        with torch.no_grad():
            dist = distribution()
            act = dist.sample()
            old = dist.log_prob(act)
            target = Y[ix,act]
            adv = target-critic(inputs).squeeze(1)
        for _ in range(4):
            dist = distribution()
            ratio = (dist.log_prob(act)-old).exp()
            loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            value = (critic(inputs).squeeze(1)-target).square().mean()
            total = loss+.5*value-.01*dist.entropy().mean()
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),.5)
            opt.step()
        log.append(dict(seed=seed,epoch=epoch,return_mean=100*target.mean().item(),
                        loss=loss.item(),critic=value.item()))
    return dict(mean=mu.tolist(),std=sd.tolist(),enabled=enabled,best=successes.mean(0).tolist(),
                ppo=[v.detach().tolist() for v in actor.parameters()],bandit=bandit.tolist(),
                supervised=w.tolist(),fields=FIELDS,seed=seed), log
