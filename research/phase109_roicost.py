"""Separate point filtering, projection and readout costs on six fixed HOME scenes."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import write

METHODS = ('original','trim','cpu_crop','roi')


def compare(t,r,high):
    from phase09_fsm_task import bins
    import phase09_sight as view
    import phase109_roi as roi
    from phase109_rayguard import second
    rows = []
    for j in range(6):
        seed = 6089000+2*j
        xy = [.13+.015*(j//2),.19*(-1)**j]
        t.configure(seed,False)
        t.place([dict(bins.layout(seed,'round_bin')[1],xy=np.array(xy))])
        state = t.d.qpos.copy()
        _,(b,status) = bins.observe(t,r,seed,0)
        if status!='clear':
            rows.append(dict(seed=seed,status=status,commands=0))
            continue
        primary = view.crop(t,r,seed,2,b.center)
        def cpu_crop(k,bounds):
            a,c,u,v = bounds
            return roi.read(t,r,(0,0,roi.W,roi.H))[c:v,a:u]
        def run(method):
            start = perf_counter()
            if method in ('original','trim'):
                extra = second(t,high,seed,2,b)
                if method=='trim':
                    extra = [p[roi.useful(p,b)] for p in extra]
            else:
                extra,_ = roi.capture(t,r,seed,2,b,cpu_crop if method=='cpu_crop' else None)
            ready = perf_counter()
            outcome = roi.check(primary,b,extra)
            end = perf_counter()
            return outcome,extra,dict(points=sum(map(len,extra)),capture_ms=1000*(ready-start),
                       check_ms=1000*(end-ready),ms=1000*(end-start))
        expected,data,_ = run('original')
        ref = [p[roi.useful(p,b)] for p in data]
        for rep in range(4):
            for pos,method in enumerate(np.roll(METHODS,rep+j)):
                result,extra,info = run(method)
                assert result==expected
                for actual,target in zip(extra,ref):
                    kept = actual[roi.useful(actual,b)] if method=='original' else actual
                    np.testing.assert_allclose(kept,target,rtol=0,atol=1e-12)
                assert t.d.time==0 and np.array_equal(t.d.qpos,state)
                rows.append(dict(seed=seed,status=status,rep=rep,position=pos,method=method,
                         guard=result['guard'],commands=0,**info))
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,_,_),t.mj.Renderer(t.m,height=384,width=512) as high:
        rows = compare(t,r,high)
    write(ROOT/'results/phase10-roi-v1/cost.csv',rows)
    print(len(rows))
