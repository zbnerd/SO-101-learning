"""Shadow costs only. The operative guard always checks every substep."""
from time import perf_counter
import numpy as np
from phase09_withdraw_sweep import sat


def compare(v,half,xyz,U,r,dense,motion):
    c,R=v[:,0,:3],v[:,0,3:].reshape(-1,3,3)
    def exact(i):
        return 1000*sat(c[i],R[i],half,xyz,U,r)
    tic=perf_counter()
    batched=exact(slice(None))
    vector=perf_counter()-tic
    tic=perf_counter()
    scalar=np.array([exact(slice(i,i+1))[0] for i in range(len(c))])
    loop=perf_counter()-tic
    threshold=.75+motion.max()
    # Beyond 420 the left face must be clear. Bound first on just the three cube axes.
    tic=perf_counter()
    lb=1000*(abs((xyz-c)@U)-abs(U.T@R)@half-r).max(1)
    use=(lb<=threshold)|(np.arange(len(lb))<420)
    signs=lb>threshold
    signs[use]=exact(use)>threshold
    broad=perf_counter()-tic
    # Travel bound is an experimental exclusion rule only. Check for disagreements.
    tic=perf_counter()
    cache={}
    def sample(i):
        if i not in cache:
            cache[i]=exact(slice(i,i+1))[0]
        return cache[i]
    verdict=np.ones(len(c),bool)
    for i in range(420):
        verdict[i]=sample(i)>threshold
    stack=[(i,min(i+20,len(c)-1)) for i in range(420,len(c)-1,20)]
    while stack:
        a,b=stack.pop()
        verdict[a],verdict[b]=sample(a)>threshold,sample(b)>threshold
        if b-a>1 and min(sample(a),sample(b))-motion[a:b].sum()<=threshold:
            k=(a+b)//2
            stack.extend([(a,k),(k,b)])
    adaptive=perf_counter()-tic
    return dict(nbox=len(c),vector_ms=vector*1000,scalar_ms=loop*1000,
                hierarchy_ms=broad*1000,hierarchy_n=int(use.sum()),adaptive_ms=adaptive*1000,
                adaptive_n=len(cache),metric_diff=float(max(abs(batched-dense).max(),abs(scalar-dense).max())),
                hierarchy_diff=int(np.sum(signs!=(dense>threshold))),
                adaptive_diff=int(np.sum(verdict!=(dense>threshold))))
