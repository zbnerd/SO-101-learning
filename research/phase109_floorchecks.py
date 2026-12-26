"""Non-actuating controls. Simulated missing returns, actual rendered alternative views."""
from pathlib import Path
import sys
import numpy as np
from phase109_flooralloc import OUT,init,ROOT,local_rig,write


def controls(args):
    from phase109_floor import scan,capture,choose,only_hole
    from phase09_sight import crop
    from phase09_fsm_task import bins
    from phase109_shell import certified
    t,r,_,_ = args
    rows = []
    for j,xy in enumerate(((.145,.19),(.15,-.15),(.11,-.23))):
        seed = 5986000+2*j
        block,dest = bins.layout(seed,'round_bin')[:2]
        dest = dict(dest,xy=np.array(xy))
        t.configure(seed,False)
        t.place([dest])
        _,(b,why) = bins.observe(t,r,seed,0)
        assert why=='clear' and certified(b)
        for case in ('empty','occupied','absent','shifted','unseen','blind'):
            t.configure(seed,False)
            base = dict(dest,xy=dest['xy']+[.032,0.]) if case=='shifted' else dest
            t.place([] if case=='absent' else [base]+([dict(block,xy=dest['xy'])] if case=='occupied' else []))
            if case=='occupied':
                t.d.joint('block_free').qpos[2]=.018
                t.mj.mj_forward(t.m,t.d)
            q = t.d.qpos.copy()
            def occlude(clouds):
                return [c[np.linalg.norm(c[:,:2]-b.center,axis=1)>.024] for c in clouds]
            def get(i):
                c = occlude(crop(t,r,seed,i,b.center))
                return c,scan.measure(c,b)[0]
            _,first = get(2)
            clouds,info = get(12)
            if case=='blind':
                clouds = [c[c[:,0]<b.center[0]] for c in clouds]
                info = scan.measure(clouds,b)[0]
            assert not info['free']
            status,name = 'original_veto',None
            if only_hole(first,b) and only_hole(info,b):
                extra = capture(t,r,seed,12,b.center)
                if case=='unseen':
                    extra = occlude(extra)
                name,clouds,_,status = choose(clouds,b,info,extra)
            final,estimate = scan.measure(clouds,b)
            assert (estimate is not None)==(case=='empty'),(case,status,info,final)
            assert np.array_equal(q,t.d.qpos) and t.d.time==0
            rows.append(dict(seed=seed,case=case,original_mm=info.get('hole_mm'),status=status,
                camera=name,final_mm=final.get('hole_mm'),raised=final.get('raised'),
                free=final['free'],commands=0))
            print(rows[-1],flush=True)
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'controls.csv',controls(args))
