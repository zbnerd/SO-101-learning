"""Retain skipped camera pairs and distinguish first-run failures from paired final results."""
from collections import Counter
import numpy as np
from phase109_glimpsealloc import OUT,read,write,save
from phase109_glimpserecord import JOBS


def attempts(data):
    rows = []
    for job in ['glimpseold','glimpsenew','glimpsefix','glimpsecover']:
        trace = read(OUT/job/'sensing.csv')
        for item in read(OUT/job/'trials.csv'):
            seed = item['seed']
            seq = [x for x in trace if x['original']==item['original']]
            calls = [x for x in seq if x['kind']=='glimpse']
            if not calls:
                continue
            event, = calls
            if event['action']=='uncertain':
                sign = np.sign(float(next(x for x in seq if x['kind']=='evidence' and x['frame']=='2')['cube_y']))
                assert sign
                centers = [sign*x for x in (60,45,75,90,105,120,135)]
            else:
                centers = [0,60,-60,120,-120,135,-135]
            trials = [x for x in seq if x['kind']=='glimpse_pair']
            started = any(x['kind']=='glimpse_arrived' for x in seq) or event['action']=='uncertain'
            passed = any(x['status']=='confirmed' for x in trials)
            for i,center in enumerate(centers):
                if i<len(trials):
                    result = trials[i]['status']
                    assert round(float(trials[i]['pair'])*1000)==center
                    ran = 1
                elif i==len(trials) and started and not passed and event['status']=='request' and (
                        item['reason'] in ('retain_unknown','bin_disagreement','pair_shoulder','identity_conflict',
                                           'pair_stale','calibration_or_conflict')):
                    # A request stopped during its first read has no completed pair record.
                    reads = [x for x in seq[seq.index(event)+1:] if x['kind']=='bin' and x['frame']=='75'
                             and abs(float(x['shift'])*1000-center-43)<1.e-6]
                    ran = int(bool(reads))
                    result = ('interrupted_'+item['reason']) if ran else 'not_run'
                else:
                    result,ran = 'not_run',0
                rows.append(dict(seed=seed,source=job,mode=event['action'],index=i,center_mm=int(center),
                                 y1_mm=int(center)-43,y2_mm=int(center)+43,started=ran,status=result,
                                 final=int(data[seed]['source']==job),reason=item['reason']))
    return rows


def metrics(data):
    groups = {}
    for part in ('old','new','challenge'):
        cases = [x for x in data.values() if x['part']==part]
        changes = {}
        for k in ('arrival_home','recovered','selected'):
            gains = [x['seed'] for x in cases if int(x[k])>int(x['base_'+k])]
            losses = [x['seed'] for x in cases if int(x[k])<int(x['base_'+k])]
            changes[k] = dict(gains=gains,losses=losses,delta_pp=100*(len(gains)-len(losses))/len(cases))
        groups[part] = dict(n=len(cases),changes=changes,
                            unchanged=sum(int(x['same']) for x in cases),
                            calibration_stops=sum(x['first_stop']=='calibration' for x in cases))
    rec = [r for job in JOBS for r in read(OUT/job/'receipts.csv')]
    runs = [r for job in JOBS for r in read(OUT/job/'trials.csv')]
    active = [x for x in data.values() if x['turn']=='1']
    return dict(groups=groups,rollouts=len(runs),samples=sum(int(r['samples']) for r in rec),
                captures=sum(int(r['exact']) for r in rec),
                active=len(active),arrived=sum(int(r['arrived']) for r in active),
                minimum_mm=min(float(r['min_mm']) for r in active if r.get('min_mm')),
                hazards={k:sum(int(r[k] or 0) for r in runs) for k in ('collision','unexpected','drop','wrong')},
                first=Counter(x['first_stop'] for x in data.values()))


if __name__=='__main__':
    data = {r['seed']:r for r in read(OUT/'paired.csv')}
    write(OUT/'candidates.csv',attempts(data))
    save(OUT/'summary.json',metrics(data))
