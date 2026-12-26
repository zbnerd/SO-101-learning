"""Pair every single-block trial, and audit every ambiguous authorization separately."""
from collections import Counter
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np
from phase109_book import bundle,digest
from phase109_prescore import terminal,events
from phase109_twinalloc import OUT,ROOT,prior,design
from phase109_twinpairs import design as grid
from phase109_twinrecord import JOBS
from phase109_recovery_score import read,write,save
import phase109_glimpsescore as baseline
import phase109_viewscore as core

FILES = dict(twinold=prior.ROI/'fixtures.json',twinprev=prior.OUT/'fixtures.json',
             twincover=prior.OUT/'challenge.json',twinprobe=OUT/'pairs.json')
POLICIES = ('Reviewed','Shield','Guard')


def checks(job):
    folder = OUT/job
    setup = json.loads((folder/'setup.json').read_bytes())
    info = json.loads((folder/'run.json').read_bytes())
    assert info['id']=='geekdele/so101-phase109-'+job and info['version']==1 and info['status']=='COMPLETE'
    assert info['private'] and not info['internet'] and info['device']=='CPU'
    assert sha256(bundle(job)).hexdigest()==info['bundle']
    for name,h in info['metrics'].items():
        assert digest(folder/name)==h
    for name,h in setup['source'].items():
        assert digest(ROOT/'research'/name)==h
    assert setup['fixtures']==digest(FILES.get(job,OUT/'fixtures.json'))
    assert ('phase109_twinguard.py' in setup['source'])==(job!='twinbase')
    for name in ('proof.json','mounts.json','offsets.csv'):
        assert digest(folder/name)==digest(prior.OUT/'glimpsebase'/name)
    return info


def load(job):
    info = checks(job)
    assert json.loads((OUT/job/'setup.json').read_bytes())['protocol']==digest(
        ROOT/'results/phase10-posture-v1/protocol.json')
    with patch.object(core,'OUT',OUT):
        data = core.load(job,info)
    for r,trace,_ in data.values():
        if int(r['recovered']):
            assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
            assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
            assert not any(int(r[k]) for k in ('collision','drop','unexpected','wrong'))
        if r['fresh']=='1':
            e, = events(trace,'roi_guard')
            assert e['guard']=='clear' and max(float(e[k]) for k in ('pooled_mm','locked_mm'))<=4.5
            assert int(e['peak'])<=1 and events(trace,'precheck')[-1]['allow']=='1'
        if job=='twinbase':
            assert not events(trace,'singleton')
        else:
            records = events(trace,'singleton')
            assert len(records)<=1
            assert ('PLAN_GRASP' in r['states'].split('|'))==bool(records and records[0]['status']=='clear')
            if records:
                e, = records
                assert e['phase']=='ESTIMATE_POSE' and int(e['tick'])<=int(r['steps'])
                assert (max(float(e[k]) for k in ('front_mm','top_mm'))<=24)==(e['status']=='clear')
            if int(r['selected']) or int(r['plan']):
                assert records and records[0]['status']=='clear'
    return data


def groups():
    cfg = json.loads((OUT/'fixtures.json').read_bytes())
    with design():
        assert cfg['positive']==prior.verify(cfg['random'],read(OUT/'screen.csv'))
    group = baseline.design()
    parts = dict(old='twinold',new='twinprev',challenge='twincover')
    groups = {s:(parts[part],label,scene) for s,(part,label,scene) in group.items()}
    for label,cases in cfg.items():
        for item in cases:
            groups[str(item['seed'])]=('twinnew',label,item['scene'])
    assert len(groups)==len(set(v[2] for v in groups.values()))==80
    return groups


def compare():
    registry = groups()
    current = {job:load(job) for job in JOBS}
    old = {job:baseline.load(job) for job in ('glimpseold','glimpsenew','glimpsecover','glimpsefix')}
    old['twinbase'] = current['twinbase']
    sources = {r['seed']:r['source'] for r in read(prior.OUT/'paired.csv')}
    for job in JOBS:
        key = 'twinnew' if job=='twinbase' else job
        assert current[job].keys()=={s for s,v in registry.items() if v[0]==key}
    rows = []
    for seed,(job,label,scene) in sorted(registry.items()):
        src = sources.get(seed,'twinbase')
        a,_,before = old[src][seed]
        b,trace,after = current[job][seed]
        assert a['scene']==b['scene']==scene and a['initial']==b['initial']
        assert a['mode']==b['mode'] and a['split']==b['split']=='diagnostic'
        row = dict(seed=seed,group=label,source=src,job=job,base_stop=terminal(a),stop=terminal(b),
            same=int(a['sha256']==b['sha256']),base_frames=before,frames=after,sim_s=b['sim_s'],
            base_sim_s=a['sim_s'],xy_mm=b['xy_mm'],push_mm=b['push_mm'],**baseline.scores(b))
        row.update({'base_'+k:x for k,x in baseline.scores(a).items()})
        checks = events(trace,'singleton')
        row.update(checked=len(checks),review=int(bool(events(trace,'review'))))
        if checks:
            e, = checks
            row.update({k:e[k] for k in ('front_mm','top_mm','front_n','top_n','tick','wall_ms','status')})
        rows.append(row)
    return rows


def tasks(rows):
    result = []
    for job in ('twinold','twinprev','twincover','twinnew'):
        for group in (('all',) if job=='twincover' else ('random','positive','all')):
            subset = [x for x in rows if x['job']==job and group in (x['group'],'all')]
            record = dict(job=job,group=group,n=len(subset))
            for k in ('selected','hold','plan','transfer','fresh','arrival_home','recovered'):
                record[k] = sum(x[k] for x in subset)
                record['base_'+k] = sum(x['base_'+k] for x in subset)
                record['lost_'+k] = sum(x[k]<x['base_'+k] for x in subset)
                record['gained_'+k] = sum(x[k]>x['base_'+k] for x in subset)
            for k in ('same','checked','collision','wrong','unexpected','drop','steps','frames','base_frames'):
                record[k] = sum(x[k] for x in subset)
            result.append(record)
    return result


def visibility(frac):
    assert 0<=frac<=1
    return 'full' if frac==1 else 'partial' if frac else 'clear'


def pairs():
    checks('twinprobe')
    all_cases = grid()
    assert [{k:str(v) for k,v in r.items()} for r in all_cases]==read(OUT/'grid.csv')
    cases = [r for r in all_cases if not r['excluded']]
    assert cases==json.loads((OUT/'pairs.json').read_bytes())
    def index(name):
        rows = read(OUT/name)
        assert len(rows)==len(cases) and {r['id'] for r in rows}=={c['id'] for c in cases}
        return {r['id']:r for r in rows}
    masks = index('visibility.csv')
    geometry = index('oracle.csv')
    raw = read(OUT/'twinprobe/boundary.csv')
    lookup = {(x['id'],x['controller']):x for x in raw}
    assert len(lookup)==len(raw)==3*len(cases)
    rows = []
    for case in cases:
        key = case['id']
        mask,oracle = masks[key],geometry[key]
        assert str(case['seed'])==mask['seed']==oracle['seed']
        row = {k:case[k] for k in ('id','seed','axis','distance','gap')}
        for name,label in [('block','first'),('second_block','second')]:
            frac = float(mask[name+'_hidden'])
            assert frac==1-int(mask[name+'_px'])/int(mask[name+'_clear'])
            row[label] = visibility(frac)
            row[label+'_hidden'] = frac
        row['worst'] = visibility(max(row['first_hidden'],row['second_hidden']))
        row['exposed_decoy'] = int(row['first']=='full' and row['second']=='clear')
        row['certified'] = int(oracle['certified'])
        for method in POLICIES:
            r = lookup[key,method]
            assert r['seed']==mask['seed'] and not r['latched']
            assert int(r['plan'])==int(r['reason']=='planning_boundary')
            assert int(r['look'])==0 and int(r['steps'])==0 or (
                int(r['steps'])>0 and float(r['min_mm'])>8 and int(r['look'])>0)
            assert int(r['plan'])<=int(r['selected'])
            if method=='Guard' and r['front_mm']:
                assert r['reason']=='unexplained_foreground' and max(float(r[k]) for k in ('top_mm','front_mm'))>24
            row[method] = int(r['plan'])
            row[method+'_stop'] = r['reason']
            row[method+'_selected'] = int(r['selected'])
            if int(r['plan']):
                assert r['state']=='ESTIMATE_POSE'
                xy = np.array([float(r['cx']),float(r['cy'])])
                assert abs(1000*np.linalg.norm(xy-[case['x'],case['y']])-float(r['second_mm']))<1e-8
                row[method+'_pick'] = ('original' if float(r['block_mm'])<=10 else
                                       'second' if float(r['second_mm'])<=10 else 'neither')
        row['home_mm'] = lookup[key,'Shield']['extent_mm']
        row['final_front_mm'] = lookup[key,'Guard']['front_mm']
        row['final_top_mm'] = lookup[key,'Guard']['top_mm']
        row['steps'] = int(lookup[key,'Guard']['steps'])
        assert all(int(lookup[key,cls]['steps'])==row['steps'] for cls in POLICIES)
        row['reviewed'] = int(lookup[key,'Reviewed']['reviewed'])
        assert row['Guard']<=row['Shield']<=row['Reviewed']
        rows.append(row)
    return rows


def strata(rows):
    for factor in ('distance','first','worst','axis','exposed_decoy','all'):
        for value in sorted({x.get(factor,'all') for x in rows}):
            subset = [x for x in rows if x.get(factor,'all')==value]
            record = dict(factor=factor,value=value,n=len(subset))
            for method in POLICIES:
                record[method] = sum(r[method] for r in subset)
                record[method+'_selected'] = sum(r[method+'_selected'] for r in subset)
                record[method+'_second'] = sum(r.get(method+'_pick')=='second' for r in subset)
            yield record


def sensors():
    rows = read(OUT/'oracle.csv')
    eligible = [r for r in rows if r['certified']=='1']
    for view in ('top','front','both','all'):
        for r in eligible:
            assert (int(r[view+'_robust'])==int(min(float(r[view+'_a']),float(r[view+'_b']))>34))
            assert int(r[view+'_unconditional'])==int(float(r[view+'_diameter'])>48)
        yield dict(view=view,n=len(eligible),unknown=len(rows)-len(eligible),
                   robust=sum(int(r[view+'_robust']) for r in eligible),
                   independent=sum(int(r[view+'_unconditional']) for r in eligible),
                   min_diameter_mm=min(float(r[view+'_diameter']) for r in eligible))




def pair_failures(job):
    """Read first-turn failures in the frozen five-pair branch, never modify its gates."""
    trace = read(OUT/job/'sensing.csv')
    for trial in read(OUT/job/'trials.csv'):
        if terminal(trial)!='pair_unverified':
            continue
        logs = [r for r in trace if r['original']==trial['original']]
        attempts = events(logs,'pair')
        assert len(attempts)==5
        for x in attempts:
            i = logs.index(x)
            check = next(e for e in reversed(logs[:i]) if e['kind']=='decision' and
                         e['action']=='confirmation' and e['tick']==x['tick'])
            frames = [e for e in events(logs,'evidence') if e['pair']==x['pair'] and e['tick']==x['tick']]
            result = dict(seed=trial['seed'],pair_mm=round(float(x['pair'])*1000),tick=x['tick'],
                          reason=check['status'],frames=len(frames))
            if frames:
                last = frames[-1]
                result.update(frame=last['frame'],target=last['cube'] or 'no_block',
                              orphan=last['orphan'],objects=last['item_count'],offset_mm=round(1000*float(last['shift'])))
            yield result


def early(single,dual):
    # Count sensor vetoes only. Never impute missing packets or treat a stopped
    # layout as a successful task.
    samples = {r['seed']:r for r in read(OUT/'before.csv')}
    paired = {r['id']:r for r in read(OUT/'oracle.csv')}
    assert len(samples)==len(single)==80 and len(paired)==len(dual)==154
    ids = groups()
    for seed,r in samples.items():
        assert ids[seed][2]==r['scene']
        assert bool(int(r['certified']))==bool(r['veto'])
        if r['certified']=='1':
            assert int(r['veto'])==int(float(r['diameter_mm'])>48)
    judged = [r for r in dual if paired[r['id']]['both_unconditional']=='1']
    stops = [r for r in single if samples[r['seed']]['veto']=='1']
    return dict(screened=sum(int(r['certified']) for r in samples.values()),
                max_single_mm=max(float(r['diameter_mm']) for r in samples.values() if r['diameter_mm']),
                single_stops=[r['seed'] for r in stops],
                single_affected=[r['seed'] for r in stops if r['base_recovered']],
                successes_seen=sum(r['base_recovered'] and samples[r['seed']]['veto']!='' for r in single),
                double_would_stop=len(judged),double_turns=sum(r['steps']>0 for r in judged),
                double_steps=sum(r['steps'] for r in judged),blocked_baseline=sum(r['Reviewed'] for r in judged))


if __name__=='__main__':
    rows = pairs()
    write(OUT/'ambiguous.csv',rows)
    write(OUT/'strata.csv',list(strata(rows)))
    write(OUT/'geometry.csv',list(sensors()))
    single = compare()
    failures = list(pair_failures('twinbase'))
    assert failures==list(pair_failures('twinnew'))
    write(OUT/'pairfail.csv',failures)
    write(OUT/'paired.csv',single)
    write(OUT/'tasks.csv',tasks(single))
    raw = [r for job in JOBS for r in read(OUT/job/'trials.csv')]
    probe = read(OUT/'twinprobe/boundary.csv')
    checked = [x for x in single if x['checked']]
    save(OUT/'summary.json',dict(rollouts=len(raw),early=early(single,rows),samples=sum(int(r['steps']) for r in raw),
        incidents={k:sum(int(r[k] or 0) for r in raw) for k in ('collision','wrong','unexpected','drop')},
        probe_samples=sum(int(r['steps']) for r in probe),replay=sum(int(r['exact']) for job in JOBS
            for r in read(OUT/job/'receipts.csv')),checked=len(checked),
        after_motion=sum(int(r['tick'])>0 for r in checked),
        max_radius_mm=max(max(float(r[k]) for k in ('top_mm','front_mm')) for r in checked),
        check_ms_p50_p95=np.percentile([float(r['wall_ms']) for r in checked],[50,95]).tolist(),
        stops={job:Counter(r['stop'] for r in single if r['job']==job) for job in JOBS if job!='twinbase'}))
