"""Frozen future comparison interface. No fitting or control. Score only from common verifier output."""
from time import perf_counter
import numpy as np

def candidates(knots,model,limit):
    if model not in ('mse','directional','kmeans','diffusion') or not 1<=limit<=32:
        raise ValueError('model or budget')
    values=np.asarray(knots,dtype=float)
    if values.ndim!=2 or values.shape[1]!=5 or len(values)>32 or not np.isfinite(values).all():
        raise ValueError('expected up to 32 five-axis waypoint vectors')
    unique=list(dict.fromkeys(map(tuple,values)))
    if model=='mse' and len(unique)!=1:
        raise ValueError('one deterministic MSE output')
    return np.asarray(unique[:limit])

def evaluate(pl,case,goal,inputs,model,proposal,limit=32,seconds=float('inf')):
    """A single 5D intermediate stop. Same solver, locked gripper and immutable goal for all arms."""
    from phase109_paths import check,choose
    start=perf_counter()
    values=candidates(proposal(inputs),model,limit)
    rows=[]
    for i,mid in enumerate(values):
        if perf_counter()-start>=seconds: break
        chain=[np.r_[mid,pl.state.q[5]],goal]
        row,_=check(pl,f'{model}{i}',chain,goal,case)
        row['elapsed']=perf_counter()-start
        if row['elapsed']>seconds: row.update(valid=0,reason='timeout')
        rows.append(row)
    return dict(method=model,unique=len(values),verified=len(rows),unverified=len(values)-len(rows),
                chosen=choose(rows,[x['name'] for x in rows]),rows=rows)
