"""Local, stationary verification of both stacked vetoes through Task.inspect."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import write
from phase109_soloobstacle import BoxDepth,OFFSETS


def stationary(t,r):
    import phase09_sight as view
    from phase09_fsm_task import Task,Supervisor,bins,Stop
    import phase109_precheck as low
    import phase109_roi as high
    from phase109_roiprobe import add_box
    from phase109_floor import scan
    seed = 5996000
    t.configure(seed,False)
    dest = dict(bins.layout(seed,'round_bin')[1],xy=np.array([.145,.19]))
    t.place([dest])
    _,(b,status) = bins.observe(t,r,seed,0)
    assert status=='clear'
    anchor = t.d.body('round_bin').xpos.copy()+[0.,0.,.004]
    reader = BoxDepth(t,r,anchor)
    state,start = t.d.qpos.copy(),t.d.time
    result = []
    original = high.capture
    empty = (0,0,0,0)
    cases = [('empty',empty)]+[(mode,(x,y,2,4)) for mode in ('static','late') for x,y in OFFSETS]
    for mode,box in cases:
        reader.select(*(box if mode=='static' else empty))
        log = []
        s = Supervisor(None,None)
        a = SimpleNamespace(s=s,tape=SimpleNamespace(steps=0),
            c=SimpleNamespace(state='VERIFY_FREE_SPACE'),guard=SimpleNamespace(instance=SimpleNamespace(bin=b)),
            robot=lambda:(t.d.qpos[t.qa].copy(),t.d.qvel.copy(),t.d.ctrl.copy()),
            record=lambda k,**v:log.append((k,v)),go=lambda st:None,again=lambda why:None,
            observed=lambda **obs:None)
        def crop(t,r,seed,index):
            return view.crop(t,r,seed,index,b.center)
        def inject(t,low_reader,seed,index,prior):
            assert low_reader is reader
            def depth(k,rect):
                add_box(t,r,reader.box if mode!='late' else
                    (np.array([box[2],box[2],box[3]])*.0005,anchor+np.array([*box[:2],box[3]/2])*.001))
                return high.read(t,r,rect)
            return original(t,r,seed,index,prior,render=depth)
        def inspect(i):
            return scan.measure(scan.depths(t,reader,seed,i),b)
        allowed = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(scan,'depths',crop))
            stack.enter_context(patch.object(high,'capture',inject))
            low.attach(a,stack)
            high.attach(a,stack)
            try:
                allowed = Task.inspect(a,inspect)[1] is not None
            except Stop as error:
                assert str(error)==s.latched and str(error).startswith(('precheck_','roi_'))
        assert allowed==(getattr(a.c,'occupancy','')=='free_patch')
        assert np.array_equal(t.d.qpos,state) and t.d.time==start
        detail = [v for k,v in log if k=='roi_guard']
        prior = [v for k,v in log if k=='precheck']
        assert len(detail)<=1 and len(detail)==sum(v['allow'] for v in prior)
        if mode=='late':
            assert detail
        result.append(dict(mode=mode,x_mm=box[0],y_mm=box[1],
            prior=int(bool(detail)),guard=detail[0]['guard'] if detail else 'not_run',
            pixels=detail[0]['pixels'] if detail else None,peak=detail[0]['peak'] if detail else None,latch=s.latched,
            authorized=int(allowed),commands=0))
    return result


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,_,_):
        rows = stationary(t,r)
    write(ROOT/'results/phase10-roi-v1/controls.csv',rows)
    print(len(rows),sum(r['authorized'] for r in rows[1:]))
