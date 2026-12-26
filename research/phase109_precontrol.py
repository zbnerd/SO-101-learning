"""Local native-depth check of the actual inspect callback. No actuation."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import write
from phase109_soloobstacle import BoxDepth,OFFSETS,SIZES


def stationary(t,r):
    import phase09_sight as view
    from phase09_fsm_task import Task,Supervisor,bins,Stop
    from phase109_precheck import attach,bank
    from phase109_preprobe import check_case
    seed = 5996000
    t.configure(seed,False)
    dest = dict(bins.layout(seed,'round_bin')[1],xy=np.array([.145,.19]))
    t.place([dest])
    _,(b,status) = bins.observe(t,r,seed,0)
    assert status=='clear'
    reader = BoxDepth(t,r,t.d.body('round_bin').xpos.copy()+[0,0,.004])
    state,start = t.d.qpos.copy(),t.d.time
    result = []
    for box in [(0,0,0,0)]+[(x,y,w,h) for w,h in SIZES for x,y in OFFSETS]:
        expected = check_case(t,reader,seed,b,box)
        ledger = []
        # Use the same native depth buffers, calibration and per-index sensor noise.
        supervisor = Supervisor(None,None)
        a = SimpleNamespace(s=supervisor,tape=SimpleNamespace(steps=0),
            c=SimpleNamespace(state='VERIFY_FREE_SPACE'),guard=SimpleNamespace(instance=SimpleNamespace(bin=b)),
            robot=lambda:(t.d.qpos[t.qa].copy(),t.d.qvel.copy(),t.d.ctrl.copy()),
            record=lambda k,**v:ledger.append((k,v)),go=lambda st:None,again=lambda why:None,
            observed=lambda **obs:None)
        def crop(t,reader,seed,index):
            return view.crop(t,reader,seed,index,b.center)
        def inspect(i):
            return bank.scan.measure(bank.scan.depths(t,reader,seed,i),b)
        allowed = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(bank.scan,'depths',crop))
            attach(a,stack)
            try:
                allowed = Task.inspect(a,inspect)[1] is not None
            except Stop as e:
                assert str(e)==supervisor.latched and str(e).startswith('precheck_')
        assert allowed==bool(expected['combined'])
        assert allowed==(getattr(a.c,'occupancy','')=='free_patch')
        assert np.array_equal(t.d.qpos,state) and t.d.time==start
        assert sum(k=='precheck' for k,_ in ledger)==int(expected['views']==8)
        expected.pop('single',None)
        result.append(dict(**expected,latch=supervisor.latched,authorized=int(allowed)))
    return result


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,r,_,_):
        rows = stationary(t,r)
    write(ROOT/'results/phase10-precheck-v1/controls.csv',rows)
    print(len(rows),sum(r['baseline'] for r in rows[1:]),sum(r['authorized'] for r in rows[1:]))
