"""Match read-only obstacle tests to the real arrival steps. Do not count them as rollouts."""
from collections import Counter
from hashlib import sha256
import json

from phase109_soloobstacle import OFFSETS,SIZES
from phase109_soloscore import OUT,read,write,events
from phase109_solorecord import OCC,bundle,digest,EXTRA


def audit(job):
    parent = OCC[job]
    folder = OUT/job
    run = json.loads((folder/'run.json').read_bytes())
    assert run['version']==2 and run['private'] and not run['internet'] and run['device']=='CPU'
    assert run['status']=='COMPLETE' and run['id'].endswith('-'+job)
    assert run['bundle']==sha256(bundle(job)).hexdigest()
    assert set(run['metrics'])==set(EXTRA)
    for key,h in run['metrics'].items():
        assert digest(folder/key)==h
    meta = json.loads((folder/'probe.json').read_bytes())
    assert meta['parent']['source']==parent
    for k,h in meta['parent']['files'].items():
        assert digest(OUT/parent/k)==h
    assert digest(folder/'mounts.json')==digest(OUT/parent/'mounts.json')
    trials = {r['seed']:r for r in read(OUT/parent/'trials.csv') if r['transfer']=='1'}
    receipts = {r['original']:r for r in read(OUT/parent/'receipts.csv')}
    trace = read(OUT/parent/'sensing.csv')
    restored = read(folder/'restored.csv')
    assert len(restored)==len(trials) and set(trials)==set(meta['cases'])=={r['seed'] for r in restored}
    samples = read(folder/'obstacles.csv')
    assert len(samples)==len(restored)*84
    for check in restored:
        seed = check['seed']
        trial = trials[seed]
        assert check['commands']=='0' and float(check['diff_mm'])<1e-6
        assert receipts[trial['original']]['payload']==check['payload']
        history = [r for r in trace if r['original']==trial['original']]
        prior, = events(history,'floor_prior')
        base = events(history,'centered')[-1]
        assert prior['tick']==check['tick']
        assert abs(float(base['hole_mm'])-float(check['empty_mm']))<1e-6
        rows = [x for x in samples if x['seed']==seed]
        assert len(rows)==int(check['count'])==84
        assert Counter(x['subset'] for x in rows)==dict(empty=1,standard=56,targeted=27)
        keys = {(int(x['width']),int(x['height']),int(x['x_mm']),int(x['y_mm'])) for x in rows}
        assert len(keys)==len(rows)
        normal = {(w,h,x,y) for w,h in SIZES for x,y in OFFSETS}
        assert normal.issubset(keys)
        targets = {(int(x['x_mm']),int(x['y_mm'])) for x in rows if x['subset']=='targeted'}
        assert len(targets)==9 and not targets.intersection(OFFSETS)
        assert {(w,h,x,y) for w,h in SIZES[1:] for x,y in targets}.issubset(keys)
        assert all(-40<=v<=40 and v%5==0 for xy in targets for v in xy)
        empty, = [x for x in rows if x['subset']=='empty']
        assert trial['fresh']==empty['single']
        assert (empty['stage']=='extra')==bool(events(history,'solo'))
        for row in rows:
            assert row['commands']=='0' and row['single'] in ('0','1') and row['eight'] in ('0','1')
            if row['stage']=='extra':
                assert row['extra_views'] in ('8','9')
                assert float(row['first_mm'])>4.5 and float(row['retry_mm'])>4.5
                assert max(int(row[x]) for x in ('first_raised','retry_raised'))<=1
                if row['single']=='1':
                    assert max(float(row[x]) for x in ('solo_mm','solo_fixed'))<=4.5
                    assert max(int(row[x]) for x in ('solo_raised','solo_locked_raised'))<=1
            else:
                assert row['single']==row['eight'] and row['extra_views']=='0'
            if row['subset']=='empty':
                continue
            counts = list(map(int,row['visible'].split()))
            assert len(counts)==5+int(row['extra_views']) and sum(counts[:5])==int(row['base_px'])
            potential = list(map(int,row['possible'].split()))
            assert len(potential)==len(counts) and sum(potential[:5])==int(row['base_possible'])
            assert all(0<=c<=n for c,n in zip(counts,potential))
            if row['stage']=='extra':
                assert int(row['solo_px'])==counts[5] and int(row['solo_possible'])==potential[5]
            assert 0<=float(row['z_error_m'])<1e-6
            if row['single']=='1' and row['stage']!='extra':
                assert int(row['checked_images']) in (13,14)
                assert int(row['post_one'])>=0 and int(row['post_all'])>=0
            else:
                assert int(row['checked_images'])==len(counts)
                assert not row.get('post_all') and not row.get('post_one')
    return samples


def evidence(row):
    x = row.copy()
    triggered = row['stage']=='extra'
    single,eight = int(row['single']),int(row['eight'])
    verdict = ('both' if single and eight else 'single_only' if single else
               'eight_only' if eight else 'neither')
    unseen = row['base_px']=='0' and int(row['base_possible'])>0
    invisible = unseen and (not triggered or row['solo_px']=='0')
    x.update(verdict=verdict,triggered=int(triggered),base_hidden=int(unseen),
             all_single_hidden=int(invisible),blocked_before_extra=int(not triggered and not single),
             no_base_sample=int(row['base_px']=='0' and row['base_possible']=='0'))
    return x


def summarize(rows,**keys):
    counts = Counter(x['verdict'] for x in rows)
    return dict(**keys,n=len(rows),scenes=len({x['seed'] for x in rows}),
            triggered=sum(x['triggered'] for x in rows),
            single=sum(int(x['single']) for x in rows),eight=sum(int(x['eight']) for x in rows),
            **{k:counts[k] for k in ('both','single_only','eight_only','neither')},
            affected=len({x['seed'] for x in rows if x['verdict']=='single_only'}),
            base_hidden=sum(x['base_hidden'] for x in rows),
            no_base_sample=sum(x['no_base_sample'] for x in rows),
            no_extra_both=sum(not x['triggered'] and x['verdict']=='both' for x in rows),
            post_one_veto=sum(int(x.get('post_one') or 0)>1 for x in rows),
            post_all_veto=sum(int(x.get('post_all') or 0)>1 for x in rows))


def compare():
    pairs = {r['seed']:r for r in read(OUT/'paired.csv') if r['transfer']=='1'}
    full = [r for job in OCC for r in audit(job)]
    controls = [r for r in full if r['subset']=='empty']
    assert len(controls)==len(pairs) and {r['seed'] for r in controls}==set(pairs)
    for control in controls:
        ref = pairs[control['seed']]
        assert control['single']==ref['fresh'] and control['eight']==ref['before_fresh']
    rows = [dict(cohort=pairs[r['seed']]['cohort'],**evidence(r)) for r in full if r['subset']!='empty']
    totals = []
    by_scene = []
    for part in ('standard','targeted','combined'):
        cases = [x for x in rows if part=='combined' or x['subset']==part]
        groups = dict(all=cases,base_hidden=[x for x in cases if x['base_hidden']],
                      center=[x for x in cases if x['x_mm']==x['y_mm']=='0'],
                      hidden_extra=[x for x in cases if x['triggered'] and x['base_hidden']],
                      extra=[x for x in cases if x['triggered']],
                      no_extra=[x for x in cases if not x['triggered']])
        for key in ('success','recovered','random','positive'):
            groups[key] = [x for x in cases if x['cohort']==key]
        groups['new'] = groups['random']+groups['positive']
        for w,h in SIZES:
            groups[str(w)+'mm'] = [x for x in cases if int(x['width'])==w]
        for key,group in groups.items():
            if group:
                totals.append(summarize(group,part=part,group=key))
        for seed,ref in sorted(pairs.items()):
            by_scene.append(summarize([r for r in cases if r['seed']==seed],
                            part=part,seed=seed,cohort=ref['cohort']))
    write(OUT/'occupied.csv',rows)
    write(OUT/'probe_totals.csv',totals)
    write(OUT/'by_scene.csv',by_scene)
    write(OUT/'false_clear.csv',[x for x in rows if x['verdict']!='neither'])
    write(OUT/'empty.csv',controls)
    return totals


if __name__=='__main__':
    for x in compare():
        if x['group']=='all':
            print(x)
