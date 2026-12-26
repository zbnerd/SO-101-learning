"""Freeze paired diagnostic fixtures without observing classifier outcomes or rollouts."""
from pathlib import Path
import sys
from unittest.mock import patch
from phase109_viewgrid import ROOT,OUT,FIRST,footprint,init,local_rig,read,write
from phase109_observations import stationary,old,fingerprint
from phase109_firstgate import check
from phase109_recovery_score import save


def fixture(seed):
    with patch.dict(old.START,both=seed):
        s = old.layout('both',seed)
    return dict(seed=seed,scene=fingerprint(s),group='both',split='diagnostic')


def screen(args):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    from phase09_compare import stamp
    t,r,_,_ = args
    retained,ledger = [],[]
    for seed in range(5973000,5973600,2):
        item = fixture(seed)
        s = layout(item)
        t.configure(seed,False)
        t.place(s.props(cam.scene.prop))
        state = stamp(t,s.shape)
        x = stationary(t,r,seed)
        row = dict(item,initial=state,selected=x['selected'],status=x['status'],include=0)
        if x['certified']:
            with view.shift(t,view.CAMERAS[x['selected']]):
                packet,(b,status) = view.observe(t,r,seed,0)
                g = check(b if status=='clear' else None,0.)
                f = footprint(packet)
                row.update(f,gate=g['status'])
                if (g['status']=='continue_checks' and f['count']==2 and not f['orphan']
                        and (f['large_high'] or f['small_high'])):
                    row['include'] = 1
                    retained.append(item)
                    print('screen',len(retained),seed,flush=True)
        assert state==stamp(t,s.shape) and t.d.time==0.
        ledger.append(row)
        if len(retained)==8:
            break
    write(OUT/'screen.csv',ledger)
    assert len(retained)==8
    return retained


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    fresh = [fixture(s) for s in range(5971000,5971024,2)]
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        stress = screen(args)
    for k in ('seed','scene'):
        keys = {str(x[k]) for x in fresh+stress}
        assert len(keys)==20 and keys.isdisjoint(x[k] for x in read(FIRST/'first19.csv')+read(FIRST/'alloc.csv'))
    save(OUT/'fixtures.json',dict(random=fresh,occlusion=stress))
