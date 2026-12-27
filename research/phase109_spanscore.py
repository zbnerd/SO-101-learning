"""Reconcile timed safety probes, HOME visibility and full single-cube tasks independently."""
from collections import Counter
from unittest.mock import patch
import json
import numpy as np
import phase109_twinscore as twin
from phase109_spanalloc import prior,OUT,TWIN,design
from phase109_spanrecord import TASKS
from phase109_spanblind import cases
from phase109_recovery_score import read,write,save
from phase109_prescore import events,terminal
from phase109_glimpsescore import scores

BASE = {'spana':'twinold','spanb':'twinprev','spanc':'twinnew','spancover':'twincover',
        'spannew':'spanbase'}
FILES = dict(spana=prior.ROI/'fixtures.json',spanb=prior.OUT/'fixtures.json',spanc=TWIN/'fixtures.json',
             spancover=prior.OUT/'challenge.json',spanprobe=TWIN/'pairs.json',spanhide=OUT/'hidden.json')


def validated(job):
    # Reuse the prior experiment's provenance, receipt, endpoint and 4.5 mm ROI checks.
    with patch.multiple(twin,OUT=OUT,FILES=FILES):
        if job in TASKS:
            return twin.load(job)
        twin.checks(job)
    rows = read(OUT/job/'boundary.csv')
    indexed = {(x['id'],x['controller']):x for x in rows}
    assert len(rows)==len(indexed)
    for r in rows:
        assert not r['latched'] and r['state'] in ('OBSERVE','SELECT_TARGET','ESTIMATE_POSE')
        assert int(r['plan'])==int(r['reason']=='planning_boundary')
        assert float(r['prepare_ms'])>0 and int(r['packets'])>0
        if int(r['steps']):
            assert float(r['min_mm'])>8 and int(r['look'])>0
        if r['diameter_mm']:
            assert (float(r['diameter_mm'])>48)==(r['reason']=='wide_foreground')
        if r['reason']=='wide_foreground':
            assert r['delta']=='wide_foreground' and r['steps']==r['selected']==r['plan']=='0'
    return indexed


def probe():
    arms = validated('spanprobe')
    twin.checks('twinprobe')
    old = {x['id']:x for x in read(TWIN/'twinprobe/boundary.csv') if x['controller']=='Guard'}
    oracle = {x['id']:x for x in read(TWIN/'oracle.csv')}
    cases = json.loads((TWIN/'pairs.json').read_bytes())
    assert len(arms)==2*len(cases)==308 and len(old)==len(oracle)==len(cases)
    data = []
    for i,item in enumerate(cases):
        k = item['id']
        a,b = arms[k,'Guard'],arms[k,'Span']
        assert int(a['order'])==i%2 and int(b['order'])==1-i%2
        assert all(old[k][x]==a[x] for x in ('reason','steps','selected','plan','look','state'))
        assert a['seed']==b['seed']==oracle[k]['seed']==str(item['seed'])
        assert bool(b['diameter_mm'])==bool(int(oracle[k]['certified']))
        if b['diameter_mm']:
            assert abs(float(b['diameter_mm'])-float(oracle[k]['both_diameter']))<1e-6
        row = dict(id=k,seed=item['seed'],distance=item['distance'],first=a['controller'] if i%2==0 else b['controller'],
                   base_stop=a['reason'],stop=b['reason'],diameter_mm=b['diameter_mm'],check_ms=b['diameter_ms'])
        for field in ('steps','look','selected','plan','packets','detections','prepare_ms'):
            cast = float if field=='prepare_ms' else int
            row['base_'+field],row[field] = cast(a[field]),cast(b[field])
        row['saved_s'] = (row['base_steps']-row['steps'])/600
        data.append(row)
    return data


def timing(rows):
    for group in ('all','Guard','Span','turn','no_turn'):
        data = [r for r in rows if group in ('all',r['first'],'turn' if r['base_steps'] else 'no_turn')]
        result = dict(group=group,n=len(data),saved_s=sum(r['base_steps']-r['steps'] for r in data)/600)
        for prefix in ('base_',''):
            for field in ('steps','look','selected','plan','packets','detections'):
                result[prefix+field] = sum(r[prefix+field] for r in data)
            times = [r[prefix+'prepare_ms'] for r in data]
            result[prefix+'sum_s'] = sum(times)/1000
            result[prefix+'p50_ms'],result[prefix+'p95_ms'] = np.percentile(times,[50,95])
        result['faster'] = sum(r['prepare_ms']<r['base_prepare_ms'] for r in data)
        result['paired_median_saved_ms'] = np.median([r['base_prepare_ms']-r['prepare_ms'] for r in data])
        yield result


def screen():
    arms = validated('spanhide')
    items = cases()
    assert items==json.loads((OUT/'hidden.json').read_bytes()) and len(arms)==180
    labels = {r['id']:r for r in read(OUT/'blind.csv')}
    pixels = {r['id']:r for r in read(OUT/'obstruction.csv')}
    records = []
    assert len(pixels)==len(labels)==len(items)
    for i,item in enumerate(items):
        k = item['id']
        facts = labels[k]
        assert facts['diameter_mm']==pixels[k]['diameter_mm']
        blocked = int(pixels[k]['blocked'])
        row = dict(id=k,parent=item['parent'],seed=item['seed'],background=item['background'],
                   width=item['width'],blocked=blocked,diameter_mm=float(facts['diameter_mm']),
                   both_hidden=int(facts['top_block']==facts['front_block']=='0'))
        for index,policy in enumerate(('Guard','Span','Protected')):
            r = arms[k,policy]
            assert int(r['order'])==(index-i)%3
            assert str(item['seed'])==r['seed']
            if policy!='Guard':
                assert abs(row['diameter_mm']-float(r['diameter_mm']))<1e-6
            if policy=='Protected' and r['reason']!='wide_foreground':
                assert int(r['ref_pixels'])==blocked
            row[policy] = int(r['plan'])
            row[policy+'_stop'] = r['reason']
            row[policy+'_steps'] = int(r['steps'])
            if r['plan']=='1':
                row[policy+'_second_mm'] = float(r['second_mm'])
                row[policy+'_original_mm'] = float(r['block_mm'])
        records.append(row)
    return records


def screen_counts(rows):
    for mode,w in dict.fromkeys((r['background'],r['width']) for r in rows):
        group = [r for r in rows if r['width']==w and r['background']==mode]
        assert len(group)==12
        result = dict(background=mode,width=w,n=len(group),both_hidden=sum(r['both_hidden'] for r in group),
            wide=sum(r['diameter_mm']>48 for r in group),min_mm=min(r['diameter_mm'] for r in group),
            max_mm=max(r['diameter_mm'] for r in group))
        for policy in ('Guard','Span','Protected'):
            result[policy] = sum(r[policy] for r in group)
        yield result


def registry():
    cfg = json.loads((OUT/'fixtures.json').read_bytes())
    with design():
        assert cfg['positive']==prior.verify(cfg['random'],read(OUT/'screen.csv'))
    reverse = {v:k for k,v in BASE.items()}
    groups = {s:(reverse[job],part,scene) for s,(job,part,scene) in twin.groups().items()}
    for part,rows in cfg.items():
        for r in rows:
            groups[str(r['seed'])] = ('spannew',part,r['scene'])
    assert len(groups)==len(set(x[2] for x in groups.values()))==104
    return groups


def compare():
    groups = registry()
    precomputed = {r['seed']:r for r in read(TWIN/'before.csv')}
    rows = []
    for job,original in BASE.items():
        a = validated(original) if original=='spanbase' else twin.load(original)
        b = validated(job)
        assert a.keys()==b.keys()=={s for s,g in groups.items() if g[0]==job}
        for s in sorted(a):
            old,_,prev = a[s]
            new,trace,frames = b[s]
            assert old['initial']==new['initial'] and old['scene']==new['scene']==groups[s][2]
            assert old['mode']==new['mode'] and old['split']==new['split']=='diagnostic'
            before = scores(old)
            rec = dict(seed=s,job=job,group=groups[s][1],source=original,same=int(old['sha256']==new['sha256']),
                       base_stop=terminal(old),stop=terminal(new),base_frames=prev,frames=frames,
                       base_sim_s=old['sim_s'],sim_s=new['sim_s'],push_mm=new['push_mm'],**scores(new))
            rec.update({'base_'+k:v for k,v in before.items()})
            d = events(trace,'diameter')
            first = next(e for e in trace if e['kind'] in ('first','pending'))
            assert first['tick']=='0' and (first['status']=='continue_checks')==bool(d)
            if s in precomputed:
                prev_obs = precomputed[s]
                assert (prev_obs['certified']=='1')==(first['status']!='unknown')
                if d:
                    assert abs(float(d[0]['diameter_mm'])-float(prev_obs['diameter_mm']))<1e-6
            rec.update(first=first['status'],checked=len(d),final=len(events(trace,'singleton')))
            if d:
                e, = d
                assert e['tick']=='0' and e['phase']=='OBSERVE' and trace.index(e)>trace.index(first)
                assert (float(e['diameter_mm'])>48)==(e['status']=='wide_foreground')
                rec.update(diameter_mm=e['diameter_mm'],check_ms=e['wall_ms'])
            rows.append(rec)
    return rows


def totals(data):
    for name in [*BASE,'all']:
        selected = [r for r in data if name in ('all',r['job'])]
        for group in (('all','random','positive') if name=='spannew' else ('all',)):
            rows = [r for r in selected if group in ('all',r['group'])]
            result = dict(job=name,group=group,n=len(rows))
            for k in ('selected','hold','fresh','arrival_home','recovered','steps','frames'):
                for prefix in ('base_',''):
                    result[prefix+k] = sum(x[prefix+k] for x in rows)
            for k in ('same','checked','final'):
                result[k] = sum(x[k] for x in rows)
            result.update(lost=sum(x['base_recovered']>x['recovered'] for x in rows),
                          gained=sum(x['base_recovered']<x['recovered'] for x in rows))
            yield result


def summary(single,duals,occluded):
    trials = [x for job in TASKS for x in read(OUT/job/'trials.csv')]
    captures = [x for job in TASKS for x in read(OUT/job/'receipts.csv')]
    assert len(trials)==len(captures)==128
    ref = read(OUT/'reference.csv')
    assert {(r['seed'],r['width']) for r in ref}=={(r['seed'],w) for r in single for w in ('0','30')}
    checked = [r for r in single if r['checked']]
    timings = [float(r['check_ms']) for r in checked]
    return dict(rollouts=len(trials),samples=sum(int(r['steps']) for r in trials),
        exact=sum(int(x['exact']) for x in captures),
        incidents={k:sum(int(r[k] or 0) for r in trials) for k in ('collision','unexpected','wrong','drop')},
        first=Counter(r['first'] for r in single),single_checked=len(checked),single_max_mm=max(float(x['diameter_mm']) for x in checked),
        single_check_ms=np.percentile(timings,[50,95]).tolist(),
        single_stops=Counter(r['stop'] for r in single),
        fresh_stops=Counter(r['stop'] for r in single if r['job']=='spannew'),
        single_reference_blocked={w:sum(int(r['blocked'])>0 for r in ref if r['width']==w) for w in ('0','30')},
        double_stops=Counter(r['stop'] for r in duals),
        double_check_ms=np.percentile([float(r['check_ms']) for r in duals if r['check_ms']],[50,95]).tolist(),
        hidden_steps={k:sum(r[k+'_steps'] for r in occluded) for k in ('Guard','Span','Protected')})


if __name__=='__main__':
    duals = probe()
    write(OUT/'dual.csv',duals)
    write(OUT/'time.csv',list(timing(duals)))
    occluded = screen()
    write(OUT/'occluded.csv',occluded)
    write(OUT/'conditions.csv',list(screen_counts(occluded)))
    single = compare()
    write(OUT/'paired.csv',single)
    write(OUT/'tasks.csv',list(totals(single)))
    save(OUT/'summary.json',summary(single,duals,occluded))
