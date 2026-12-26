"""Verify full-frame and ROI ledgers including transfers, blocked cases and repeated clocks."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np

from phase109_book import ROOT,digest,bundle,ROI_REPLAY,roi_parent
from phase109_rayalloc import OUT as RAYS
from phase109_roialloc import OUT,fixture,history,qualifies,read,write,save
from phase109_roirecord import FILES
from phase109_prescore import KEYS,events,terminal
from phase109_soloobstacle import OFFSETS,SIZES
import phase109_viewscore as core

from phase109_floor import ANGLES
from phase109_roi import W,H

METHODS = ('full','roi','tile')
FULL = W*H*8


def design():
    f = json.loads((OUT/'fixtures.json').read_bytes())
    screen = read(OUT/'screen.csv')
    assert f['random']==[fixture(x) for x in range(6071000,6071024,2)]
    assert [int(x['seed']) for x in screen]==list(range(6073000,int(screen[-1]['seed'])+2,2))
    assert all(qualifies(x)==int(x['include']) and fixture(int(x['seed']))['scene']==x['scene']
               for x in screen)
    assert f['positive']==[fixture(int(x['seed'])) for x in screen if x['include']=='1']
    assert len(f['positive'])==12 and screen[-1]['include']=='1'
    for k in ('seed','scene'):
        prior = {x[k] for p in history() for x in read(p)}
        keys = {str(x[k]) for x in screen+f['random']}
        assert len(keys)==len(screen)+12 and keys.isdisjoint(prior)
    return {str(x['seed']):key for key in ('random','positive') for x in f[key]}


def tasks():
    classes = design()
    data = {}
    for job in ('roibase','roinew'):
        folder = OUT/job
        run = json.loads((folder/'run.json').read_bytes())
        cfg = json.loads((folder/'setup.json').read_bytes())
        assert cfg['fixtures']==digest(OUT/'fixtures.json')
        assert cfg['protocol']==digest(ROOT/'results/phase10-posture-v1/protocol.json')
        assert ('phase109_roi.py' in cfg['source'])==(job=='roinew')
        for k,v in cfg['source'].items():
            assert digest(ROOT/'research'/k)==v
        with patch.object(core,'OUT',OUT):
            data[job] = core.load(job,run)
        assert classes.keys()==data[job].keys()
    rows = []
    for seed,group in classes.items():
        a,left,n = data['roibase'][seed]
        b,right,m = data['roinew'][seed]
        assert all(a[k]==b[k] for k in ('scene','initial','preclose','hold','transfer',
                                         'look_sha','selected','push_mm','qualified'))
        assert not events(left,'roi_guard') and not events(right,'ray_guard')
        scans = events(right,'roi_guard')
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
            ref, = events(left,'ray_guard')
            for k in ('index','guard','peak','pooled','locked_count','pooled_mm','locked_mm','tick'):
                assert ref[k]==e[k],(seed,k)
            p, = events(right,'precheck')
            assert p['tick']==e['tick'] and e['index']==p['index']
            assert int(b['fresh'] or 0)==int(e['guard']=='clear')
            row.update(branch=p['branch'],pre_ms=p['wall_ms'],base_ms=ref['wall_ms'],
                       base_scan_ms=ref['scan_ms'],pixels=int(e['pixels']),
                       **{k:e[k] for k in ('tick','guard','wall_ms','scan_ms','pooled','locked_mm','pooled_mm')})
        for prefix,r in [('base_',a),('',b)]:
            row.update({prefix+k:int(r[k] or 0) for k in KEYS})
            row[prefix+'arrival_home'] = int(all(int(r[k] or 0) for k in ('hold','seated60','home15','home')))
            if int(r['recovered']):
                assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
                assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
        assert row['fresh']==row['base_fresh'] and row['same']
        rows.append(row)
    return rows


def key(x):
    return tuple(x[k] for k in ('seed','subset','x_mm','y_mm'))


def validate_views(row,views):
    assert row['commands']=='0' and row['full']==row['roi']
    fired = int(row['combined'])
    assert int(row['diagnostic'])==int(not fired and row['subset']=='edge')
    assert all(row[k] in ('0','1') and int(row[k])<=fired for k in METHODS)
    if not (fired or int(row['diagnostic'])):
        assert not views and not row['pixels'] and not row['roi_guard']
        return
    assert len(views)==8 and tuple(int(v['angle']) for v in views)==ANGLES
    assert sum(int(v['pixels']) for v in views)==int(row['pixels'])
    for v in views:
        l,t,r,b = [int(v[k]) for k in ('left','top','right','bottom')]
        assert 0<=l<r<=W and 0<=t<b<=H and int(v['pixels'])==(r-l)*(b-t)
        assert int(v['needed'])==int(v['kept'])<=int(v['original'])
        assert float(v['depth_delta_m'])==0 and 0<=float(v['delta_m'])<1e-12
        assert 0<=int(v['tile_over_50um'])<=int(v['tile_changed'])<=int(v['pixels'])
    for method in METHODS:
        assert int(row[method])==int(fired and row[method+'_guard']=='clear')
        if row[method]=='1':
            assert max(float(row[method+'_'+k]) for k in ('pooled_mm','locked_mm'))<=4.5
            assert int(row[method+'_peak'])<=1
    for k in ('guard','views','peak','pooled','locked_count','pooled_mm','locked_mm','raised','rim'):
        assert row['full_'+k]==row['roi_'+k],(key(row),k)


def locations(rows,parent):
    expected = {('empty',0,0,0,0)}|{('stress',x,y,2,4) for x,y in OFFSETS}
    if parent in ('raybase','roibase'):
        rng = np.random.default_rng([int(rows[0]['seed']),109,604])
        expected.update(('jitter',x+dx,y+dy,2,4) for (x,y),(dx,dy) in
                        zip(OFFSETS,rng.uniform(-2,2,(14,2))))
    if parent=='roibase':
        edge = [(-88,0),(88,0),(0,-88),(0,88)]+[(x,y) for x in (-62,62) for y in (-62,62)]
        expected.update(('edge',x,y,2,4) for x,y in edge)
        targets = {(int(x['x_mm']),int(x['y_mm'])) for x in rows if x['subset']=='targeted'}
        assert len(targets)==9 and not targets.intersection(OFFSETS)
        assert all(v%5==0 and abs(v)<=40 for xy in targets for v in xy)
        for group,points,sizes in [('standard',OFFSETS,SIZES),('targeted',targets,SIZES[1:])]:
            expected.update((group,x,y,w,h) for w,h in sizes for x,y in points)
    actual = {(x['subset'],float(x['x_mm']),float(x['y_mm']),int(x['width']),int(x['height'])) for x in rows}
    assert actual==expected and len(rows)==len(expected)


def medians(samples,empty):
    assert len(samples)==9
    out = dict(seed=empty['seed'],parent=empty['parent'],part=empty['part'],
               pixels=int(empty['pixels']),fraction=int(empty['pixels'])/FULL)
    assert {(int(x['rep']),x['method']) for x in samples}=={(i,k) for i in range(3) for k in METHODS}
    assert {(int(x['rep']),int(x['position'])) for x in samples}=={(i,j) for i in range(3) for j in range(3)}
    for k in METHODS:
        selected = [x for x in samples if x['method']==k]
        assert {int(x['position']) for x in selected}=={0,1,2}
        assert all(x['guard']==empty[k+'_guard'] for x in selected)
        assert all(int(x['pixels'])==(FULL if k=='full' else out['pixels']) for x in selected)
        assert len({x['points'] for x in selected})==1
        for x in selected:
            assert abs(float(x['capture_ms'])+float(x['check_ms'])-float(x['ms']))<1e-6
        for field in ('ms','capture_ms','check_ms','points'):
            out[k+'_'+field] = float(np.median([float(x[field]) for x in selected]))
    out.update(saved_ms=out['full_ms']-out['roi_ms'],saved_pct=100*(1-out['roi_ms']/out['full_ms']))
    return out


def audit(job):
    folder = OUT/job
    run = json.loads((folder/'run.json').read_bytes())
    assert run['version']==1 and run['private'] and not run['internet'] and run['device']=='CPU'
    assert run['bundle']==sha256(bundle(job)).hexdigest() and set(run['metrics'])==set(FILES)
    for k,v in run['metrics'].items():
        assert digest(folder/k)==v
    info = json.loads((folder/'probe.json').read_bytes())
    assert tuple(info['parents'])==ROI_REPLAY[job]
    arrivals = {}
    for name,files in info['parents'].items():
        p = roi_parent(name)
        assert all(digest(p/k)==v for k,v in files.items())
        rec = {x['original']:x for x in read(p/'receipts.csv')}
        for x in read(p/'trials.csv'):
            if x['transfer']=='1':
                arrivals[x['seed']] = name,rec[x['original']]['payload'],x['fresh']
    rows = read(folder/'cases.csv')
    poses = read(folder/'restored.csv')
    assert len(poses)==len(arrivals)
    assert {x['seed'] for x in poses}==set(info['cases'])==set(arrivals)=={x['seed'] for x in rows}
    views,clocks = defaultdict(list),defaultdict(list)
    for v in read(folder/'views.csv'):
        views[key(v)].append(v)
    for v in read(folder/'times.csv'):
        clocks[v['seed']].append(v)
    old = {key(x):x for f in sorted(RAYS.glob('ray?/cases.csv')) for x in read(f)
           if x['seed'] in arrivals and x['subset'] in ('empty','stress','jitter')}
    times = []
    for p in poses:
        seed = p['seed']
        name,payload,approved = arrivals[seed]
        group = [x for x in rows if x['seed']==seed]
        assert p['commands']=='0' and float(p['diff_mm'])<1e-6 and int(p['count'])==len(group)
        assert p['payload']==payload
        locations(group,name)
        for r in group:
            assert r['parent']==name
            assert max(float(r[k] or 0) for k in ('lo_error_m','hi_error_m'))<1e-6
            r.update(part='new' if name=='roibase' else 'prior',job=job)
            validate_views(r,views.pop(key(r),[]))
            if name!='roibase':
                x = old.pop(key(r))
                assert x['fine']==r['full']
                for k in ('stage','first_mm','last_mm','combined'):
                    assert x[k]==r[k]
                if x['combined']=='1':
                    for k in ('guard','peak','pooled','locked_count','locked_mm','pooled_mm'):
                        assert x['fine_'+k]==r['full_'+k]
        empty, = [x for x in group if x['subset']=='empty']
        assert empty['full']==approved
        times.append(medians(clocks.pop(seed),empty))
    assert not old and not views and not clocks
    return rows,times


def summarize(rows,part,suite):
    return dict(part=part,suite=suite,n=len(rows),poses=len({r['seed'] for r in rows}),
        **{k:sum(int(x[k]) for x in rows) for k in ('combined','diagnostic',*METHODS)},
        same=sum(x['full']==x['roi'] for x in rows),
        tile_diff=sum(x['full']!=x['tile'] for x in rows),
        tile_rim=sum(x.get('full_rim')!=x.get('tile_rim') for x in rows),
        tile_raised=sum(x.get('full_raised')!=x.get('tile_raised') for x in rows))


def timing(part,key,rows):
    x = np.array([float(r[key]) for r in rows])
    return dict(part=part,field=key,n=len(x),mean=x.mean(),median=np.median(x),
                p05=np.percentile(x,5),p95=np.percentile(x,95),maximum=max(x),minimum=min(x))


def report():
    pairs = tasks()
    done = [audit(job) for job in ROI_REPLAY]
    rows = sum([x for x,_ in done],[])
    times = sum([x for _,x in done],[])
    empty = {r['seed']:r for r in rows if r['subset']=='empty'}
    prior = {x['seed'] for x in read(RAYS/'by_scene.csv')}
    assert len(empty)==len(times) and set(empty)==prior|{x['seed'] for x in pairs if x['base_transfer']}
    assert len(prior)==57
    for p in pairs:
        if p['base_transfer']:
            e = empty[p['seed']]
            assert int(e['roi'])==p['fresh'] and int(e['pixels'])==p['pixels']
            for k in ('guard','pooled','pooled_mm','locked_mm'):
                assert p[k]==e['roi_'+k]
    write(OUT/'paired.csv',pairs)
    write(OUT/'by_scene.csv',times)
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
    totals,clocks = [],[]
    for group in ('prior','new','all'):
        def select(*suites):
            return [r for r in rows if group in ('all',r['part']) and r['subset'] in suites]
        for suite,items in [('empty',select('empty')),('stress',select('stress')),
                            ('jitter',select('jitter')),('main',select('standard','targeted')),
                            ('edge',select('edge')),('small',select('stress','jitter'))]:
            if items:
                totals.append(summarize(items,group,suite))
        for k in ('fraction','full_ms','roi_ms','tile_ms','saved_ms','saved_pct',
                  'full_capture_ms','roi_capture_ms','full_check_ms','roi_check_ms',
                  'full_points','roi_points'):
            clocks.append(timing(group,k,[r for r in times if group in ('all',r['part'])]))
    for k in ('base_ms','wall_ms','base_scan_ms','scan_ms'):
        clocks.append(timing('closed',k,[p for p in pairs if p['base_fresh']]))
    write(OUT/'totals.csv',totals)
    write(OUT/'timing.csv',clocks)
    write(OUT/'triggers.csv',[x for x in rows if x['subset']!='empty' and int(x['combined'])])
    print('new',counts[-1]['recovered'],stops['new'])
    for r in totals:
        print(*r.values())
    print('faster',sum(x['saved_ms']>0 for x in times),'of',len(times))


if __name__=='__main__':
    report()
