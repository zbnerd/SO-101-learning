"""Phase 10i. Published bounds, disjoint assignments and post-hoc gates. No physical labels in observe()."""
import numpy as np

SEEDS = (43,47,53)
TRAIN = tuple(range(3610000,3610006))
VALID = tuple(range(3611000,3611006))
FAULT = {3612000:"empty",3612002:"unilateral"}
METHODS = ("jaw_fsm","jaw_scratch","jaw_full","jaw_ppo","jaw_sac","jaw_scratch_ppo","jaw_scratch_sac")
DECISIONS = (18,34)
BOUND = .0006
# Extra software check only. The existing joint limits, arm derivatives and supervisor remain mandatory.
JAW_LIMITS = (.75,25.,1300.)
BATCH = 3


def method(name):
    if name not in METHODS:
        raise ValueError("unknown controller")
    alg = name.rsplit("_",1)[1]
    model = "fsm" if name=="jaw_fsm" else "scratch" if "scratch" in name else "full"
    return model,alg if alg in ("ppo","sac") else None


def observe(q,tcp,xy,width,base,pads,frame):
    """Two calibrated sensors, encoders, FK relative to last accepted RGB-D estimate and base action."""
    x = np.r_[q,(xy-tcp[:2])/.005,(width-.028)/.003,(base-q[5])/.01,
              np.array(pads)/12.,frame/50.]
    if frame not in DECISIONS or x.shape!=(13,) or not np.isfinite(x).all():
        raise ValueError("jaw observation")
    return x.astype("f")


def propose(base,previous,j,z):
    """One decision per 16-frame block, smooth bounded pulse at 30 Hz. No clipping."""
    if not 0<=j<50 or len(previous)!=3 or not np.isfinite([base,*previous,z]).all():
        raise ValueError("jaw stream")
    n = j-DECISIONS[0]
    delta = float(BOUND*np.tanh(z)*np.sin(np.pi*((n%16)+1)/17)**2) if n>=0 else 0.
    u = float(base)+delta
    history = np.r_[previous,u,[u,u] if j==49 else []]
    peaks = []
    for _ in range(3):
        history = np.diff(history)*30
        peaks.append(float(np.max(np.abs(history))))
    return u,delta,peaks


def permit(trains,valid,fault):
    """One unsafe event or missing challenge blocks an algorithm. Compare to matched base."""
    from phase10_residual_spec import eligible,incident
    def clean(r):
        return not (incident(r) or int(r.get("recontacts") or 0) or int(r.get("unsafe") or 0))
    def ok(rows,seeds):
        return sorted(int(r["seed"]) for r in rows)==sorted(seeds) and all(map(clean,rows))
    ranks,approved = {},[]
    for label in METHODS:
        _,algo = method(label)
        rows = [r for r in valid if r["policy"]==label]
        counts = {k:sum(int(r[k]) for r in rows) for k in ("complete","strict_complete","hold")}
        safe = ok(rows,VALID) and eligible(rows)
        if algo:
            subset = [r for r in trains if r["algo"]==algo]
            neg = [r for r in fault if r["policy"]==label]
            base = "jaw_scratch" if "scratch" in label else "jaw_full"
            safe = (safe and base in approved and ok(subset,TRAIN*len(SEEDS))
                    and all(any(int(r["decisions"]) and int(r["replica"])==s for r in subset)
                            for s in SEEDS)
                    and ok(neg,FAULT) and all(int(r["pass_case"]) for r in neg)
                    and counts["complete"]>=ranks[base]["complete"])
        if safe:
            approved.append(label)
        ranks[label] = dict(counts,eligible=bool(safe))
    return ranks,approved
