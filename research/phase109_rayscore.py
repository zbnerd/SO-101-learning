"""Audit task outcomes and compare old, repeated and denser depth evidence."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np

from phase109_book import ROOT,digest,bundle,RAY_REPLAY
from phase109_prealloc import OUT as PRIOR
from phase109_rayalloc import OUT,fixture,qualifies,read,write,save
from phase109_rayrecord import FILES
from phase109_prescore import KEYS,events,terminal
from phase109_soloobstacle import OFFSETS,SIZES
import phase109_viewscore as core

CONDITIONS = ('repeat','fine','minus','plus')
LEVELS = ('lo','hi')


def design():
    f = json.loads((OUT/'fixtures.json').read_bytes())
    screen = read(OUT/'screen.csv')
    assert f['random']==[fixture(x) for x in range(6041000,6041024,2)]
    assert [int(x['seed']) for x in screen]==list(range(6043000,int(screen[-1]['seed'])+2,2))
    assert all(qualifies(x)==int(x['include']) and fixture(int(x['seed']))['scene']==x['scene']
               for x in screen)
    assert f['positive']==[fixture(int(x['seed'])) for x in screen if x['include']=='1']
    assert len(f['positive'])==12 and screen[-1]['include']=='1'
    for k in ('seed','scene'):
        prior = {x[k] for p in [PRIOR/'screen.csv',*PRIOR.glob('pre*/trials.csv')] for x in read(p)}
        keys = {str(x[k]) for x in screen+f['random']}
        assert len(keys)==len(screen)+12 and keys.isdisjoint(prior)
    return {str(x['seed']):key for key in ('random','positive') for x in f[key]}


def tasks():
    classes = design()
    data = {}
    for job in ('raybase','raynew'):
        folder = OUT/job
        run = json.loads((folder/'run.json').read_bytes())
        cfg = json.loads((folder/'setup.json').read_bytes())
        assert cfg['fixtures']==digest(OUT/'fixtures.json')
        assert cfg['protocol']==digest(ROOT/'results/phase10-posture-v1/protocol.json')
        assert ('phase109_rayguard.py' in cfg['source'])==(job=='raynew')
        for k,v in cfg['source'].items():
            assert digest(ROOT/'research'/k)==v
        with patch.object(core,'OUT',OUT):
            data[job] = core.load(job,run)
        assert classes.keys()==data[job].keys()
    rows = []
    for seed,group in classes.items():
        a,left,n = data['raybase'][seed]
        b,right,m = data['raynew'][seed]
        assert all(a[k]==b[k] for k in ('scene','initial','preclose','hold','transfer',
                                         'look_sha','selected','push_mm','qualified'))
        assert not events(left,'ray_guard')
        scans = events(right,'ray_guard')
        assert len(scans)==int(a['fresh'] or 0)
        for kind in ('floor_prior','precheck','centered'):
            before,after = events(left,kind),events(right,kind)
            assert len(before)==len(after)
            for u,v in zip(before,after):
                for k in ('index','hole_mm','raised','coverage','floor','allow','guard','tick','pooled'):
                    assert u.get(k,'')==v.get(k,''), (kind,k,seed)
        row = dict(seed=seed,group=group,base_stop=terminal(a),stop=terminal(b),
                   base_checks=n,checks=m,same=int(a['sha256']==b['sha256']),
                   push_mm=b['push_mm'],false_stop=int(int(a['fresh'] or 0)>int(b['fresh'] or 0)))
        if scans:
            e, = scans
            p, = events(right,'precheck')
            assert p['tick']==e['tick'] and e['index']==p['index']
            assert int(b['fresh'] or 0)==int(e['guard']=='clear')
            row.update(branch=p['branch'],pre_ms=p['wall_ms'],base_ms=events(left,'precheck')[0]['wall_ms'],
                       **{k:e[k] for k in ('tick','guard','wall_ms','scan_ms','pooled','locked_mm','pooled_mm')})
        for prefix,r in [('base_',a),('',b)]:
            row.update({prefix+k:int(r[k] or 0) for k in KEYS})
            row[prefix+'arrival_home'] = int(all(int(r[k] or 0) for k in ('hold','seated60','home15','home')))
            if int(r['recovered']):
                assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
                assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
        assert row['fresh']<=row['base_fresh'] and (row['same'] or row['false_stop'])
        rows.append(row)
    return rows


def validate_policy(r):
    assert r['commands']=='0' and r['examined']==r['combined']
    for name in CONDITIONS:
        assert r[name] in ('0','1') and r[name]<=r['combined']
        guard = r.get(name+'_guard','')
        if r['combined']=='0':
            assert not guard
        else:
            assert guard and (guard=='clear')==(r[name]=='1')
            if guard=='clear':
                assert int(r[name+'_views'])==8 and int(r[name+'_peak'])<=1
                assert max(float(r[name+k]) for k in ('_pooled_mm','_locked_mm'))<=4.5
    if r.get('n_low'):
        assert r['n_low']=='13' and r['n_high']=='8' and float(r['error'])<1e-6
    if r['subset'] not in ('stress','jitter'):
        return
    for level in LEVELS:
        def get(k):
            return int(r[level+'_'+k])
        assert get('visible')==sum(get(k) for k in ('outside','above','low','used'))
        assert get('used')==get('ideal')-get('lost')+get('gained')
        assert 0<=get('primary')<=get('used')<=get('over25')<=get('over20')<=get('visible')
        assert get('top')<=get('ideal')<=get('visible')
        assert get('pooled')>=get('used')
    if r['combined']=='1':
        assert int(r['lo_pooled'])==int(r['pooled'])<=1 and r['hi_pooled']==r['fine_pooled']


def locations(rows,fresh):
    seed = int(rows[0]['seed'])
    counts = dict(empty=1,stress=14)
    if fresh:
        counts.update(standard=56,targeted=27,jitter=14)
    assert Counter(r['subset'] for r in rows)==counts
    actual = {(r['subset'],float(r['x_mm']),float(r['y_mm']),int(r['width']),int(r['height']))
              for r in rows}
    expected = {('empty',0,0,0,0)}|{('stress',x,y,2,4) for x,y in OFFSETS}
    if fresh:
        rng = np.random.default_rng([seed,109,604])
        expected.update(('jitter',x+dx,y+dy,2,4) for (x,y),(dx,dy) in
                        zip(OFFSETS,rng.uniform(-2,2,(14,2))))
        targets = {(x,y) for g,x,y,w,h in actual if g=='targeted'}
        assert len(targets)==9 and not targets.intersection(OFFSETS)
        assert all(v%5==0 and abs(v)<=40 for xy in targets for v in xy)
        for g,points,sizes in [('standard',OFFSETS,SIZES),('targeted',targets,SIZES[1:])]:
            expected.update((g,x,y,w,h) for x,y in points for w,h in sizes)
    assert actual==expected and len(rows)==len(actual)


def check_pixels(cases,pixels):
    by_key = defaultdict(list)
    for p in pixels:
        by_key[tuple(p[k] for k in ('seed','subset','x_mm','y_mm','level'))].append(p)
    for r in cases:
        if r['subset'] not in ('stress','jitter') or r['combined']!='1':
            continue
        for lev in LEVELS:
            key = tuple(r[k] for k in ('seed','subset','x_mm','y_mm'))+(lev,)
            pts = by_key.pop(key,[])
            assert len(pts)==len({(p['camera'],p['u'],p['v']) for p in pts})==int(r[lev+'_visible'])
            for col,rule in [('ideal',lambda p:float(p['truth_mm'])>3),
                             ('used',lambda p:int(p['used'])),
                             ('top',lambda p:abs(float(p['truth_mm'])-4)<.01)]:
                assert sum(rule(p) for p in pts)==int(r[lev+'_'+col])
            for p in pts:
                scale = 2 if lev=='hi' and int(p['camera'])>=5 else 1
                assert 0<=int(p['u'])<256*scale and 0<=int(p['v'])<192*scale
                assert (p['used']=='1')==(p['inside']=='1' and float(p['sensed_mm'])>3)
    assert not by_key


def audit(job):
    folder = OUT/job
    fresh = job=='rayd'
    run = json.loads((folder/'run.json').read_bytes())
    assert run['version']==1 and run['private'] and not run['internet'] and run['device']=='CPU'
    assert run['bundle']==sha256(bundle(job)).hexdigest() and set(run['metrics'])==set(FILES)
    for k,v in run['metrics'].items():
        assert digest(folder/k)==v
    info = json.loads((folder/'probe.json').read_bytes())
    assert tuple(info['parents'])==RAY_REPLAY[job]
    old,arrivals = {},{}
    for name,files in info['parents'].items():
        parent = (OUT if fresh else PRIOR)/name
        assert all(digest(parent/k)==v for k,v in files.items())
        receipts = {x['original']:x['payload'] for x in read(parent/'receipts.csv')}
        for x in read(parent/'trials.csv'):
            if x['transfer']=='1':
                arrivals[x['seed']] = receipts[x['original']]
        if not fresh:
            for x in read(parent/'probes.csv'):
                if x['subset'] in ('stress','empty'):
                    old[x['seed'],x['subset'],x['x_mm'],x['y_mm']] = x
    rows = read(folder/'cases.csv')
    check_pixels(rows,read(folder/'rays.csv'))
    poses = read(folder/'restored.csv')
    assert len(poses)==len(arrivals)
    assert {x['seed'] for x in poses}==set(info['cases'])==set(arrivals)=={x['seed'] for x in rows}
    for p in poses:
        group = [x for x in rows if x['seed']==p['seed']]
        assert p['commands']=='0' and float(p['diff_mm'])<1e-6 and int(p['count'])==len(group)
        assert p['payload']==arrivals[p['seed']]
        locations(group,fresh)
        for r in group:
            validate_policy(r)
            if not fresh:
                x = old.pop((r['seed'],r['subset'],r['x_mm'],r['y_mm']))
                for k in ('stage','baseline','combined','first_mm','first_raised','last_mm',
                          'last_raised','guard','pooled','visible','possible','locked_count'):
                    assert x.get(k,'')==r.get(k,''),(p['seed'],k)
            r.update(job=job,part='new' if fresh else 'prior')
    assert not old
    return rows


def summarize(rows,part,suite):
    result = dict(part=part,suite=suite,n=len(rows),poses=len({r['seed'] for r in rows}),
                  affected=len({r['seed'] for r in rows if r['combined']=='1'}),
                  **{k:sum(int(r[k]) for r in rows) for k in ('combined',*CONDITIONS)})
    if suite in ('stress','jitter','misses'):
        for lev in LEVELS:
            for k in ('visible','ideal','used','top','outside','above','low','primary',
                      'lost','gained','over25','over20'):
                values = [int(r[lev+'_'+k]) for r in rows]
                result[lev+'_'+k] = sum(values)
                if k in ('visible','ideal','top','used','over25','over20'):
                    result[lev+'_'+k+'_lt2'] = sum(n<2 for n in values)
                    result[lev+'_'+k+'_median'] = float(np.median(values)) if values else None
    return result


def report():
    pairs = tasks()
    rows = sum([audit(job) for job in RAY_REPLAY],[])
    empty = {r['seed']:r for r in rows if r['subset']=='empty'}
    prior = {r['seed']:r for r in read(PRIOR/'paired.csv') if r['transfer']=='1'}
    assert set(empty)==set(prior)|{r['seed'] for r in pairs if r['base_transfer']}
    assert len(prior)==49
    for p in pairs:
        if not p['base_transfer']:
            continue
        e = empty[p['seed']]
        assert int(e['fine'])==p['fresh'] and e['fine_guard']==p['guard']
        assert p['pooled']==e['fine_pooled']
        assert all(abs(float(p[k])-float(e['fine_'+k]))<1e-6 for k in ('pooled_mm','locked_mm'))
    write(OUT/'paired.csv',pairs)
    fields = ['same','false_stop','checks','base_checks']
    for prefix in ('base_',''):
        fields.extend(prefix+k for k in (*KEYS,'arrival_home'))
    counts,stops = [],{}
    for name in ('random','positive','new'):
        sub = [r for r in pairs if name in ('new',r['group'])]
        counts.append(dict(group=name,n=len(sub),**{k:sum(r[k] for r in sub) for k in fields}))
        stops[name] = dict(Counter(r['stop'] for r in sub))
    write(OUT/'tasks.csv',counts)
    save(OUT/'stops.json',stops)
    totals,clocks,scenes = [],[],[]
    for group in ('prior','new','all'):
        def select(*suites):
            return [r for r in rows if group in ('all',r['part']) and r['subset'] in suites]
        for suite,items in [('empty',select('empty')),('stress',select('stress')),
                            ('jitter',select('jitter')),('main',select('standard','targeted')),
                            ('misses',[x for x in select('stress') if int(x['combined'])]),
                            ('hidden',[x for x in select('stress') if int(x['base_possible']) and not int(x['base_px'])])]:
            if items:
                totals.append(summarize(items,group,suite))
        for k in ('repeat_ms','fine_ms'):
            clocks.append(timing(group,k,select('empty')))
    for k in ('wall_ms','scan_ms','base_ms','pre_ms'):
        clocks.append(timing('new',k,[p for p in pairs if p['base_fresh']]))
    for seed,first in sorted(empty.items()):
        sub = [x for x in rows if x['seed']==seed and x['subset']=='stress']
        scenes.append(dict(seed=seed,cohort=prior[seed]['cohort'] if seed in prior else design()[seed],
                           empty=first['fine'],fine_ms=first['fine_ms'],repeat_ms=first['repeat_ms'],
                           **summarize(sub,first['part'],'stress')))
    write(OUT/'by_scene.csv',scenes)
    write(OUT/'totals.csv',totals)
    write(OUT/'timing.csv',clocks)
    misses = [x for x in rows if x['subset']!='empty' and x['combined']=='1']
    write(OUT/'misses.csv',misses)
    print('new',counts[-1],stops['new'])
    for r in totals:
        print(*list(r.values())[:10])
    for x in clocks:
        print(x)


def timing(part,key,rows):
    x = [float(r[key]) for r in rows]
    assert min(x)>0
    return dict(part=part,field=key,n=len(x),mean=np.mean(x),median=np.median(x),
                p95=np.percentile(x,95),maximum=max(x))


if __name__=='__main__':
    report()
