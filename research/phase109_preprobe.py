"""Post-run, non-actuating depth challenges on sealed blocks, in a second process."""
from unittest.mock import patch
import multiprocessing as mp

import numpy as np
import phase09_sight as view
import phase109_evidence as ev
import phase109_floor as bank
import phase109_occlude as restored
from phase109_precheck import assess,verdict
from phase109_soloobstacle import OFFSETS,SIZES,BoxDepth


def check_case(t,reader,seed,b,box):
    reader.select(*box)
    clouds = view.crop(t,reader,seed,2,b.center)
    first,est = bank.scan.measure(clouds,b)
    info,index = first,2
    if est is None:
        index = 12
        clouds = view.crop(t,reader,seed,index,b.center)
        info,est = bank.scan.measure(clouds,b)
    stage = 'first' if index==2 else 'retry'
    detail = dict(guard='not_run',views=0)
    old = est is not None
    if old:
        detail = assess(clouds,b,info,bank.capture(t,reader,seed,index,b.center))
    elif bank.only_hole(first,b) and bank.only_hole(info,b):
        stage = 'extra'
        extra = bank.capture(t,reader,seed,index,b.center)
        name,out,checks,status = bank.choose(clouds,b,info,extra)
        old = bank.scan.measure(out,b)[1] is not None
        assert old==(name is not None)
        detail = dict(guard=status,views=8,pooled=checks[-1].get('raised'),
                      locked_count=checks[-1]['raised_locked'])
    result = verdict(first,detail)
    row = dict(seed=seed,x_mm=box[0],y_mm=box[1],width=box[2],height=box[3],
               first_mm=first.get('hole_mm'),first_raised=first.get('raised'),
               last_mm=info.get('hole_mm'),last_raised=info.get('raised'),stage=stage,
               baseline=int(old),memory=int(old and not result['prior_veto']),
               multiview=int(old and detail['guard']=='clear'),
               combined=int(old and result['allow']),commands=0,**detail)
    if reader.box is None:
        # Reuse replay()'s empty-decision assertion. Remove this alias on export.
        row['single'] = row['combined']
        bank.capture(t,reader,seed,12,b.center)
    else:
        visible = list(reader.count.values())
        possible = list(reader.potential.values())
        assert len(visible)==len(possible)==5+detail['views']
        row.update(visible=' '.join(map(str,visible)),possible=' '.join(map(str,possible)),
                   base_px=sum(visible[:5]),base_possible=sum(possible[:5]),
                   extra_px=sum(visible[5:]),checked_images=len(visible),z_error_m=reader.error)
    return row


def probe(t,r,seed,prior,targeted):
    state,clock = t.d.qpos.copy(),t.d.time
    anchor = t.d.body('round_bin').xpos.copy()+[0.,0.,.004]
    reader = BoxDepth(t,r,anchor)
    # Same 83 occupied cases as before. Smaller stressors are a separate stratum.
    cases = [('empty',0,0,0,0)]
    for name,locations,sizes in [('standard',OFFSETS,SIZES),('targeted',targeted,SIZES[1:]),
                                 ('stress',OFFSETS,[(2,4)])]:
        cases.extend((name,x,y,w,h) for w,h in sizes for x,y in locations)
    rows = []
    for label,x,y,w,h in cases:
        assert np.linalg.norm(np.abs([x,y])+w/2)<101
        rows.append(dict(subset=label,**check_case(t,reader,seed,prior,(x,y,w,h))))
    assert np.array_equal(state,t.d.qpos) and t.d.time==clock
    return rows


def worker(jobs):
    with patch.object(restored,'probe',probe):
        return restored.worker(jobs)


def main():
    root = ev.OUT
    trials = ev.read(root/'trials.csv')
    receipts = ev.read(root/'receipts.csv')
    trace = ev.read(root/'sensing.csv')
    jobs = []
    for row in trials:
        history = [x for x in trace if x['original']==row['original']]
        assert int(row['transfer'] or 0)==sum(x['kind']=='floor_prior' for x in history)
        if row['transfer']=='1':
            rec, = [x for x in receipts if x['original']==row['original']]
            jobs.append((row,rec,history,root))
    assert jobs
    with mp.get_context('spawn').Pool(3) as pool:
        results = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    for _,rows in results:
        del rows[0]['single']
    ev.table('restored.csv',[x for x,_ in results])
    ev.table('probes.csv',[r for _,rows in results for r in rows])


if __name__=='__main__':
    main()
