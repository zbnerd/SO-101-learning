"""Native depth insertion smoke test at rest, without a task or planner."""
import numpy as np
from time import perf_counter
from phase109_soloobstacle import probe


def segmentation(t,r):
    """Reproduce missing 28 mm box with a negative segmentation ID."""
    rows = []
    r.enable_depth_rendering()
    r.update_scene(t.d,camera="top",scene_option=t.opts)
    empty=r.render().copy()
    sc,mj=r.scene,t.mj
    g=sc.geoms[sc.ngeom]
    sc.ngeom+=1
    for seg in [-11,-1,sc.ngeom-1]:
        g.segid=seg
        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.full(3,.014),np.array([.145,.19,.018]), np.eye(3).ravel(),np.array([.9,.2,.12,1.],np.float32))
        rows.append(dict(before=seg,after=g.segid,changed=int((empty-r.render()>.00005).sum())))
    r.disable_depth_rendering()
    assert all(x['before']==x['after'] for x in rows)
    assert not any(x['changed'] for x in rows[:2]) and rows[2]['changed']>0
    return rows


if __name__=='__main__':
    from pathlib import Path
    import sys
    from phase109_collect import ROOT,init,local_rig
    from phase109_recovery_score import write
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,p,_):
        from phase09_fsm_task import bins
        seed = 5996000
        dest = dict(bins.layout(seed,'round_bin')[1],xy=np.array([.145,.19]))
        t.configure(seed,False)
        t.place([dest])
        _,(b,why) = bins.observe(t,r,seed,0)
        assert why=='clear'
        write(ROOT/'results/phase10-solo-v1/segid.csv',segmentation(t,r))
        start = perf_counter()
        rows = probe(t,r,seed,b)
        print('seconds',perf_counter()-start,len(rows),rows[0],rows[1],flush=True)
        write(ROOT/'results/phase10-solo-v1/controls.csv',rows)
