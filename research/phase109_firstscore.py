"""Phase 10.9 ledger checks. Inputs kept separate from the controller."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import json
import sys
import numpy as np

from phase109_firstgate import evaluate,gap_mm
from phase109_observations import OUT,PRIOR,assign,read,write,save,digest
import phase109_recovery_score as parent
from phase109_book import bundle

BASE = '9d623b99b11b66d243709072691458416e766703'
RUN = OUT/'firstobs'
FIELDS = ('center_mm','dx_mm','dy_mm','radial_mm','abs_radial_mm','outside_mm','vs_prior_mm','prior_outside_mm','sigma_mm')


def audit_dependency():
    prior = PRIOR.parent
    base = read(prior/'shoulder.csv')
    checks = []
    for r in base:
        x,y = float(r['center_x']),float(r['center_y'])
        radius,pad = float(r['radius_mm']),float(r['pad_mm'])
        test = evaluate([x,y],0.,radius,pad)
        assert abs(test['zero_mm']-float(r['zero_mm']))<1e-9
        assert abs(test['home_upper_mm']-float(r['home_upper_mm']))<1e-9
        assert test['home_upper_mm']<0
        checks.append(dict(seed=r['seed'],**test))
    # Verify the independent mm formula against the previous per-trajectory box points.
    residual = []
    for job in ('posture','postx','posty'):
        for x in read(prior/job/'sensing.csv'):
            if x['kind']!='sweep' or x['original'] not in ('bin_4851002_C','bin_4851022_C'):
                continue
            assert x['link']=='shoulder' and x['geom']=='9'
            c = [float(x[k]) for k in ('center_x','center_y')]
            v = gap_mm(c,float(x['pan']),float(x['radius_mm'])+float(x['pad_mm']))
            residual.append(abs(v-float(x['upper_mm'])))
    assert len(residual)==324 and max(residual)<1e-8
    return dict(base=BASE,inputs=['measured center','registered radius floor and measured radius',
        'shell buffer','link allowance','observation uncertainty','pan','calibrated shoulder box'],
        invariant_at_fixed_pan=['pad direction','wrist roll','carry height','carry pitch','offset','approach cost'],
        condition='Vertical overlap. HOME pan in [-0.01,0.01]. A positive value never approves motion.',
        prior_calibration=digest(prior/'calibration.json'),prior_observations=checks,
        sweeps=len(residual),max_abs_mm=max(residual))


def missingness(fixed,records):
    """Post-hoc selection check only. The minimum allowance is defined even without a fit."""
    counts = Counter()
    for row,res in zip(fixed,records,strict=True):
        assert row['seed']==res['seed']
        ref = evaluate([float(row['truth_x']),float(row['truth_y'])],0.,117.,14.)
        region = 'excluded' if ref['home_upper_mm']<=0 else 'not_excluded'
        for part in (res['part'],'all'):
            counts[part,region,res['source']] += 1
    report = []
    for part in ('measure','check','all'):
        for region in ('excluded','not_excluded'):
            n = {key:counts[part,region,key] for key in ('stationary','look','unknown')}
            report.append(dict(part=part,oracle_131mm=region,n=sum(n.values()),**n))
    write(OUT/'missingness.csv',report)
    return report[-2:]


def observation_errors():
    fixed,again = read(OUT/'observations.csv'),read(OUT/'look.csv')
    shots = {r['seed']:r for r in again}
    assert len(fixed)==len({r['scene'] for r in fixed})==len({r['initial'] for r in fixed})==300
    for k in ('seed','scene','initial'):
        assert not ({x[k] for x in fixed} & {x[k] for x in read(PRIOR/'trials.csv')})
    assert set(shots)=={r['seed'] for r in fixed if r['certified']=='0'} and len(shots)==len(again)
    assert read(OUT/'alloc.csv')==[{k:str(v) for k,v in r.items()} for r in assign()]
    records = []
    for row,item in zip(fixed,assign(),strict=True):
        assert all(row[k]==str(v) for k,v in item.items()) and row['issued']=='0'
        after = row['seed'] in shots
        selected = shots.get(row['seed'],row)
        assert selected['initial']==row['initial']
        res = dict(seed=row['seed'],part=row['part'],group=row['group'],first=row['status'],
                   final=selected['status'],steps=int(selected.get('steps',0)),
                   source='unknown',gate='unknown')
        if selected['certified']=='1':
            x,y,rad,u = [float(selected[k]) for k in ('x','y','r_mm','sigma_mm')]
            tx,ty,truth = [float(row[k]) for k in ('truth_x','truth_y','truth_r_mm')]
            assert abs(truth-104.5032115271364)<1e-8
            radius = max(105.,rad)+12.
            pad = 10.+u
            error = np.hypot(x-tx,y-ty)*1000
            assert abs(error-float(selected['center_mm']))<1e-8
            assert abs(rad-truth-float(selected['radial_mm']))<1e-8
            assert abs(abs(rad-truth)-float(selected['abs_radial_mm']))<1e-8
            assert abs(error+truth-rad-float(selected['outside_mm']))<1e-8
            g = evaluate([x,y],0.,radius,pad)
            status = 'placement_infeasible' if g['home_upper_mm']<=0 else 'continue_checks'
            if not after and status!='placement_infeasible' and g['zero_mm']<=0:
                status = 'start_blocked'
            if after:
                assert status==selected['gate'] and res['steps']>0
            # Score-only sensitivity. Same pad, registered radius floor and geometry.
            ref = evaluate([tx,ty],0.,max(105.,truth)+12.,pad)
            res.update(source='look' if after else 'stationary',gate=status,
                       zero_mm=g['zero_mm'],home_upper_mm=g['home_upper_mm'],
                       reference_upper_mm=ref['home_upper_mm'],reference_change=int(
                           (g['home_upper_mm']<=0)!=(ref['home_upper_mm']<=0)),
                       prior_outside_mm=error+truth-max(105.,rad),
                       **{k:float(selected[k]) for k in FIELDS if k in selected})
        records.append(res)
    write(OUT/'errors.csv',records)
    percentiles,counts = [],[]
    for part in ('measure','check','all'):
        rows = [x for x in records if part=='all' or x['part']==part]
        for group in ('narrow','bin','both','all'):
            r = [x for x in rows if group=='all' or x['group']==group]
            counts.append(dict(part=part,group=group,n=len(r),
                **{k:sum(x['source']==k for x in r) for k in ('stationary','look','unknown')},
                **{k:sum(x['gate']==k for x in r) for k in ('placement_infeasible','start_blocked','continue_checks')},
                sensitivity_changes=sum(x.get('reference_change',0) for x in r)))
        for source in ('stationary','look','available'):
            a = [x for x in rows if x['source']!='unknown' and source in ('available',x['source'])]
            for metric in FIELDS:
                values = [x[metric] for x in a]
                quant = np.percentile(values,[0,5,50,95,99,100],method='linear')
                percentiles.append(dict(part=part,source=source,metric=metric,n=len(a),
                    mean=np.mean(values),**dict(zip(('min','p05','p50','p95','p99','max'),quant))))
    write(OUT/'counts.csv',counts)
    write(OUT/'quantiles.csv',percentiles)
    return dict(counts=counts[-1],oracle_131mm=missingness(fixed,records),
                observation_ticks=sum(x['steps'] for x in records),
                invalid=dict(Counter(x['final'] for x in records if x['gate']=='unknown')))


def center_sensitivity(still,trace):
    """Oracle for attribution only. Keep the actual radius floor and link pad when available."""
    fits = {x['original'].split('_')[1]:x for x in trace if x['kind']=='first' and x['zero_mm']}
    result = []
    for seed,row in sorted(still.items()):
        x = fits.get(seed)
        radius,pad = (float(x['radius_mm']),float(x['pad_mm'])) if x else (117.,14.)
        c = [float(row['truth_x']),float(row['truth_y'])]
        ref = evaluate(c,0.,radius,pad)
        score = dict(seed=seed,allowance='frozen' if x else 'minimum',required_mm=radius+pad,
                     oracle_zero_mm=ref['zero_mm'],oracle_home_upper_mm=ref['home_upper_mm'])
        if x:
            delta = np.array([float(x['center_x']),float(x['center_y'])])-c
            score.update(center_mm=1000*np.linalg.norm(delta),observed_zero_mm=x['zero_mm'],
                         observed_home_upper_mm=x['home_upper_mm'],
                         changed=int((ref['home_upper_mm']<=0)!=(float(x['home_upper_mm'])<=0)))
        result.append(score)
    write(OUT/'oracle19.csv',result)
    return [r['seed'] for r in result if r.get('changed')]


def trial_scores():
    runs = json.loads((OUT/'runs.json').read_bytes())
    run, = runs
    assert run['version']==1 and run['status']=='COMPLETE' and run['device']=='CPU'
    assert run['bundle']==sha256(bundle('firstobs')).hexdigest()
    assert all(digest(RUN/k)==v for k,v in run['metrics'].items())
    old = {r['original']:r for r in read(PRIOR/'trials.csv')}
    new = read(RUN/'trials.csv')
    assert len(new)==len(old)==19 and set(old)=={r['original'] for r in new}
    still = {r['seed']:r for r in read(OUT/'first19.csv')}
    receipts = {r['original']:r for r in read(RUN/'receipts.csv')}
    trace = read(RUN/'sensing.csv')
    prior = read(PRIOR/'sensing.csv')
    stages = read(RUN/'stages.csv')
    assert len(receipts)==len(still)==len(new)
    assert len(set(r['initial'] for r in new))==19
    info = []
    for r in sorted(new,key=lambda x:x['seed']):
        name,seed = r['original'],r['seed']
        prev = old[name]
        assert all(r[k]==prev[k] for k in ('initial','scene','split','mode','seed','group','look_sha'))
        assert still[seed]['initial']==r['initial']
        assert r['steps']==receipts[name]['samples'] and receipts[name]['exact']==receipts[name]['comparisons']
        assert '|'.join(x['state'] for x in stages if x['original']==name)==r['states']
        assert int(r['steps'])<=18000
        assert len(r['sha256'])==64
        assert int(r['recovered'])==int(all(r[k]=='1' for k in
             ('hold','placed','seated60','verified','home15','home','strict','complete','strict_complete')))
        if r['recovered']=='1':
            assert not r['veto'] and r['stop']=='COMPLETE' and float(r['live_mm'])>0
        log = [x for x in trace if x['original']==name]
        first = [x for x in log if x['kind']=='first']
        assert len(first)<=1
        x = first[0] if first else {}
        if x and x['status']!='unknown':
            p = evaluate([float(x['center_x']),float(x['center_y'])],float(x['pan_start']),
                         max(105.,float(x['measured_r_mm']))+12.,10.+float(x['sigma_mm']))
            assert all(abs(p[k]-float(x[k]))<1e-8 for k in p)
            assert (x['status']=='placement_infeasible')==(p['home_upper_mm']<=0)
        if still[seed]['certified']=='1':
            assert x['tick']=='0'
            assert all(abs(float(x[a])-float(still[seed][b]))<1e-7 for a,b in
                       [('center_x','x'),('center_y','y'),('measured_r_mm','r_mm')])
        else:
            assert any(y['kind']=='pending' and y['tick']=='0' for y in log)
        blocked = r['reason'] in ('placement_infeasible','start_blocked')
        if blocked:
            assert x['status']==r['reason'] and 'SELECT_TARGET' not in r['states']
            assert r['stop']=='SAFE_STOP' and r['issued']==r['n_choices']==r['recovered']=='0'
            assert r['steps']==x['tick'] and prev['recovered']=='0'
        else:
            assert all(prev[k]==r[k] for k in ('stop','failure','reason','recovered','steps','sha256'))
        count = lambda logs:sum(y['original']==name and y['kind']=='sweep' and y['forecast']=='1' for y in logs)
        info.append(dict(seed=seed,original=name,initial=still[seed]['status'],
            first_tick=x.get('tick'),decision=x.get('status','unknown'),pan=x.get('pan_start'),
            measured_r_mm=x.get('measured_r_mm'),zero_mm=x.get('zero_mm'),
            current_mm=x.get('current_mm'),home_upper_mm=x.get('home_upper_mm'),
            old_reason=prev['reason'],reason=r['reason'],old_choices=prev['n_choices'],
            choices=r['n_choices'],old_sweeps=count(prior),sweeps=count(trace),
            ticks=int(r['steps']),issued=r['issued'],verified=r['verified'],home=r['home'],
            prior_success=prev['recovered'],success=r['recovered']))
    write(OUT/'paired.csv',info)
    failed = {'5942202','5943002','5943004'}
    details = [x for x in trace if x['original'].split('_')[1] in failed]
    write(OUT/'failure_trace.csv',[{k:v for k,v in x.items() if v!=''} for x in details])
    masks = read(OUT/'visibility.csv')
    for seed in ('5943002','5943004'):
        candidates = [x for x in details if x['original']==f'both_{seed}_pilot' and x['kind']=='object']
        for m in masks:
            if m['seed']==seed:
                assert any(all(r[k]==m[k] for k in ('frame','idx','shift','pixels','high_px')) for r in candidates)
    preview = [x for x in details if x['kind']=='preview']
    assert len(preview)==2 and all(x['limiting']=='shoulder' and x['status']=='blind_zone'
                                   and float(x['min_mm'])<8. for x in preview)
    return dict(n=len(info),center_only_changes=center_sensitivity(still,trace),
             cases=dict(Counter(x['decision'] for x in info)),
             recovered=sum(int(x['success']) for x in info),before=sum(int(x['prior_success']) for x in info),
             removed_sweeps=sum(x['old_sweeps']-x['sweeps'] for x in info),
             removed_choices=sum(int(x['old_choices'])-int(x['choices']) for x in info),
             ticks=sum(x['ticks'] for x in info),matched_images=sum(int(x['exact']) for x in receipts.values()),
             **{k:sum(int(r[k]) for r in new) for k in ('collision','unexpected','drop')})


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    save(OUT/'dependencies.json',audit_dependency())
    if sys.argv[1:]==['--preflight']:
        sys.exit(0)
    if len(sys.argv)>1:
        with patch.object(parent,'OUT',OUT):
            save(OUT/'runs.json',[parent.import_run(Path(sys.argv[1]),'firstobs',1)])
    metrics = dict(measurement=observation_errors(),replay=trial_scores())
    save(OUT/'summary.json',metrics)
    print(metrics)
