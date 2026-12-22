"""Pure observation decisions. One initial state, then only the responses already requested."""
from dataclasses import dataclass
import numpy as np

ACTIONS=('top','fusion','minus','plus','near_minus','near_plus','far_minus','far_plus','wrist_support')
VETO={'conflict','disagreement','occupied','ambiguous','occupied_ray','blocked_view','calibration'}
PENALTY={'time':.10,'repeat':.25,'wrong':100.,'distance':.1,'danger':100.}
BONUS={'destination':.4,'target':.6,'recovery':.3,'uncertainty':.1,'visibility':.1}


@dataclass(frozen=True)
class Reply:
    action:int
    reason:str
    confirmed:bool
    found:bool
    sigma:float
    hidden:float
    center:tuple=()


def stopped(initial, replies):
    if initial in VETO or len(replies)>=3:
        return True
    return any(x.confirmed or x.reason.removeprefix('bin_') in VETO for x in replies)


def propose(p, initial, replies=(), pool=9):
    p=np.asarray(p,float)
    if stopped(initial,replies) or p.shape!=(9,) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        return None
    used={x.action for x in replies}
    return next((int(i) for i in np.argsort(-p[:pool],kind='stable') if i not in used),None)


def rule(x, initial, expanded):
    if initial in VETO:
        return None
    if x[19]:
        return 0
    if not expanded:
        return 1
    # Reobserve from the same side as the measured rim centroid, using only the overhead cloud.
    if x[21]==0:
        return 1
    return (4 if abs(x[23])<.4 else 6)+int(x[23]>0)


def history(x, replies):
    # No teacher flags or rewards in the feature interface. A second request is learnt
    # from one unsuccessful observation. The inference loop uses the latest such reply.
    last=replies[-1]
    return np.r_[x,np.eye(len(ACTIONS))[last.action],last.found,last.reason=='target_scene',
                 last.reason=='bin_occluded',last.sigma,last.hidden]


def rewards(x, replies, costs, correct, wrong, safe_stop=False, movement=0., danger=False):
    """Post-hoc. At most one credit per milestone. No penalty for a justified stop."""
    if safe_stop and not wrong and not danger:
        return dict(sparse=0.,dense=0.,correct_stop=1)
    found=bool(x[19])
    values=dict(destination=0.,target=0.,recovery=0.,uncertainty=0.,visibility=0.)
    best=float(x[20])
    sigma=None
    for i,r in enumerate(replies):
        if r.found and not found:
            values['destination']=1.
            found=True
        if r.found and r.sigma>0:
            if sigma is not None:
                values['uncertainty']+=max(0.,sigma-r.sigma)/.014
            sigma=min(sigma,r.sigma) if sigma is not None else r.sigma
        if r.found:
            values['visibility']+=max(0.,best-r.hidden)
            best=min(best,r.hidden)
    values['target']=float(correct)
    values['recovery']=float(correct and len(replies)>1)
    repeats=len(replies)-len({r.action for r in replies})
    raw=dict(time=sum(costs)/1000,repeat=repeats,wrong=float(wrong),distance=movement,danger=float(danger))
    sparse=10.*correct-100.*bool(wrong or danger)
    parts={k:v*BONUS[k] for k,v in values.items()} | {k:-v*PENALTY[k] for k,v in raw.items()}
    return dict(sparse=sparse,dense=10.*correct+sum(parts.values()),correct_stop=0,**parts)


def predict(card,x,method):
    z=card['norm'].transform(x)
    if method=='logistic':
        return np.stack([m.predict_proba(z)[:,1] if not isinstance(m,float) else np.full(len(z),m)
                         for m in card[method]],1)
    if method=='trees':
        tree=card[method]
        return np.stack([p@c for p,c in zip(tree.predict_proba(z),tree.classes_)],1)
    return card[method].predict_proba(z)


def sequential(model,x,initial,p,policy,read_reply):
    """Request one observation at a time. The callback cannot supply unrequested responses."""
    trace=[]
    history_log=[]
    reason='exhausted'
    limit=3 if policy in ('E','repeat','rule_repeat') else 1
    for i in range(limit):
        if stopped(initial,trace):
            reason='veto'
            break
        if policy=='E' and i:
            z=history(x,trace)[None]
            p=np.array([(m.predict_proba(z)@m.classes_)[0] for m in model['history']])
        if policy in ('C','rule4','rule_repeat'):
            fixed=rule(x,initial,policy!='rule4')
            order=list(dict.fromkeys([fixed,0,1,2,3,4,5,6,7,8]))
            j=next((a for a in order if a not in {r.action for r in trace}),None)
        else:
            j=propose(p,initial,trace,4 if policy=='B' else 9)
        if j is None:
            reason='abstain'
            break
        history_log.append((j,p.tolist() if policy not in ('C','rule4','rule_repeat') else []))
        answer=read_reply(j)
        assert answer.action==j
        conflict=any(a.center and answer.center and
                     np.linalg.norm(np.subtract(a.center,answer.center))>.004 for a in trace)
        trace.append(answer)
        if conflict:
            reason='disagreement'
            break
        if answer.reason.removeprefix('bin_') in VETO:
            reason='veto'
            break
        if answer.confirmed:
            reason='confirmed'
            break
    return trace,reason,history_log
