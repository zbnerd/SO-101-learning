"""Compare every pose, sample, decision and denominator against the earlier ledger."""
from collections import Counter
import numpy as np
from phase109_prescore import OUT,SOLO,REFS,load,read,write,events
from phase109_soloaudit import OCC,audit as previous
from phase109_soloobstacle import OFFSETS,SIZES

POLICIES = ('baseline','memory','multiview','combined')


def key(row):
    return tuple(row[k] for k in ('seed','subset','x_mm','y_mm','width','height'))


def check_trial(rows,trial,prior,control):
    assert len(rows)==len({key(r) for r in rows})==98
    exact = {(g,x,y,w,h) for g,shapes in [('standard',SIZES),('stress',[(2,4)])]
             for w,h in shapes for x,y in OFFSETS}
    expected = {('empty',0,0,0,0)}|exact
    targets = {(int(r['x_mm']),int(r['y_mm'])) for r in rows if r['subset']=='targeted'}
    assert len(targets)==9 and not targets.intersection(OFFSETS)
    assert all(v%5==0 and abs(v)<=40 for xy in targets for v in xy)
    expected.update(('targeted',x,y,w,h) for w,h in SIZES[1:] for x,y in targets)
    assert {(g,*map(int,z)) for _,g,*z in map(key,rows)}==expected
    empty, = [r for r in rows if r['subset']=='empty']
    assert empty['combined']==(trial['fresh'] or '0') and not empty['visible']
    if control:
        action, = control
        assert all(action[k]==empty[k] for k in ('guard','views','pooled','locked_count'))
        assert int(action['prior_veto'])==int(int(empty['first_raised'])>1)
        assert action['tick']==prior['tick'] and action['allow']==empty['combined']
    for r in rows:
        assert r['commands']=='0' and all(r[k] in ('0','1') for k in POLICIES)
        history = int(r['first_raised'] or 0)>1
        r['prior_veto'] = int(history)  # Derived for the exception ledger from raw first_raised.
        old = int(r['baseline'])
        assert int(r['memory'])==int(old and not history)
        assert int(r['multiview'])==int(old and r['guard']=='clear')
        assert int(r['combined'])==min(int(r['memory']),int(r['multiview']))
        if old:
            assert r['views']=='8'
        if r['stage']=='extra':
            assert min(float(r[k]) for k in ('first_mm','last_mm'))>4.5
            assert max(int(r[k]) for k in ('first_raised','last_raised'))<=1
            assert r['views']=='8' and old==int(r['guard']=='clear')
        elif old:
            assert float(r['last_mm'])<=4.5 and int(r['last_raised'])<=1
            if r['guard']=='clear':
                assert max(float(r[k]) for k in ('locked_mm','pooled_mm'))<=4.5
                assert max(int(r[k]) for k in ('pooled','locked_count','peak'))<=1
        else:
            assert r['views']=='0' and r['guard']=='not_run'
        if r['subset']!='empty':
            actual = list(map(int,r['visible'].split()))
            possible = list(map(int,r['possible'].split()))
            assert 0<=float(r['z_error_m'])<1e-6
            assert len(actual)==len(possible)==int(r['checked_images'])==5+int(r['views'])
            assert all(0<=x<=p for x,p in zip(actual,possible))
            assert sum(actual[:5])==int(r['base_px']) and sum(possible[:5])==int(r['base_possible'])
            assert sum(actual[5:])==int(r['extra_px'])


def audit(job,archive):
    data = load(job)
    folder = OUT/job
    logs = read(folder/'restored.csv')
    probes = read(folder/'probes.csv')
    receipts = read(folder/'receipts.csv')
    arrivals = {s for s,(r,_,_) in data.items() if r['transfer']=='1'}
    assert arrivals=={r['seed'] for r in logs}=={r['seed'] for r in probes}
    assert len(logs)==len(arrivals) and len(probes)==98*len(logs)
    for record in logs:
        seed = record['seed']
        trial,trace,_ = data[seed]
        prior, = events(trace,'floor_prior')
        receipt, = [r for r in receipts if r['original']==trial['original']]
        assert record['payload']==receipt['payload']
        assert record['tick']==prior['tick'] and float(record['diff_mm'])<1e-6
        assert record['commands']=='0' and record['count']=='98'
        check_trial([x for x in probes if x['seed']==seed],trial,prior,events(trace,'precheck'))
    # A match includes the *rays*, not just the outcome on an occupied bin.
    for r in probes:
        if job=='prenew' or r['subset']=='stress':
            continue
        old = archive[key(r)]
        assert r['baseline']==old['eight'] and r['stage']==old['stage']
        assert r['first_mm']==old['first_mm'] and r['first_raised']==old['first_raised']
        if r['subset']!='empty':
            assert r['base_px']==old['base_px'] and r['base_possible']==old['base_possible']
            for k in ('visible','possible'):
                assert r[k].split()[:5]==old[k].split()[:5]
            if r['stage']=='extra':
                assert r['pooled']==old['raised_all']
            elif old['eight']=='1':
                assert r['pooled']==old['post_all']
    return probes


def summary(rows,**meta):
    old = sum(int(x['baseline']) for x in rows)
    now = sum(int(x['combined']) for x in rows)
    return dict(**meta,n=len(rows),poses=len({r['seed'] for r in rows}),
        **{k:sum(int(x[k]) for x in rows) for k in POLICIES},
        corrected=old-now,reviewed=sum(x['views']=='8' for x in rows),
        hidden=sum(x['hidden'] for x in rows),
        no_sample=sum(x['no_sample'] for x in rows),
        zero_visible=sum(x['base_px']=='0' and x['extra_px']=='0' for x in rows),
        affected=len({x['seed'] for x in rows if x['combined']=='1'}))


def compare():
    archive = {key(x):x for j in OCC for x in previous(j)}
    assert len(archive)==3360
    pairs = {x['seed']:x for x in read(OUT/'paired.csv') if x['transfer']=='1'}
    rows,empty = [],[]
    seen = set()
    for job in REFS:
        for x in audit(job,archive):
            pair = pairs[x['seed']]
            assert pair['job']==job
            x.update(cohort=pair['cohort'],part='new' if job=='prenew' else 'prior')
            if x['part']=='prior' and x['subset']!='stress':
                seen.add(key(x))
            if x['subset']=='empty':
                assert int(x['baseline'])==int(pair['base_fresh'])
                empty.append(x)
            else:
                x.update(hidden=int(x['base_px']=='0' and int(x['base_possible'])>0),
                         no_sample=int(x['base_possible']=='0'),
                         corrected=int(x['baseline'])-int(x['combined']))
                rows.append(x)
    assert seen==archive.keys() and len(empty)==len(pairs)
    assert len(rows)==len(pairs)*97
    main = [x for x in rows if x['subset']!='stress']
    assert sum(int(x['baseline']) for x in main if x['part']=='prior')==54
    summary_rows,by_scene = [],[]
    for part in ('prior','new','all'):
        section = [x for x in rows if part=='all' or part==x['part']]
        for name in ('main','standard','targeted','stress'):
            sub = [x for x in section if (name=='main' and x['subset']!='stress') or x['subset']==name]
            groups = dict(all=sub,hidden=[x for x in sub if x['hidden']],
                          center=[x for x in sub if x['x_mm']==x['y_mm']=='0'])
            for w in (28,12,6,3,2):
                groups[str(w)+'mm'] = [x for x in sub if int(x['width'])==w]
            for k,v in groups.items():
                if v:
                    summary_rows.append(summary(v,part=part,suite=name,group=k))
    for seed,pair in sorted(pairs.items()):
        for suite,group in [('main',main),('stress',[r for r in rows if r['subset']=='stress'])]:
            by_scene.append(summary([x for x in group if x['seed']==seed],
                                     suite=suite,seed=seed,cohort=pair['cohort']))
    write(OUT/'by_scene.csv',by_scene)
    write(OUT/'empty.csv',empty)
    write(OUT/'exceptions.csv',[x for x in rows if x['baseline']=='1' or x['combined']=='1'])
    write(OUT/'probe_totals.csv',summary_rows)
    return summary_rows


if __name__=='__main__':
    for row in compare():
        if row['group']=='all' and row['suite'] in ('main','stress'):
            print(row)
