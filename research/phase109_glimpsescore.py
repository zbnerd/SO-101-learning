"""Paired scores. Branch assignment is determined by frozen baseline sensing, never by outcome."""
from collections import Counter
from unittest.mock import patch
import json
import numpy as np
from phase109_glimpsealloc import OUT,ROI,ROOT,verify,save,read,write
from phase109_glimpserecord import registry,JOBS
from phase109_glimpsediag import diagnose
from phase109_glimpseextra import verify as check_extra
from phase109_prescore import terminal,events,KEYS
from phase109_book import digest
import phase109_viewscore as core


def design():
    cfg = json.loads((OUT/'fixtures.json').read_bytes())
    assert cfg['positive']==verify(cfg['random'],read(OUT/'screen.csv'))
    assert json.loads((OUT/'review.json').read_bytes())==registry()
    groups = {}
    for part,root in [('old',ROI),('new',OUT)]:
        for label,items in json.loads((root/'fixtures.json').read_bytes()).items():
            groups.update({str(x['seed']):(part,label,x['scene']) for x in items})
    extra = check_extra(read(OUT/'challenge.csv'))
    assert extra==json.loads((OUT/'challenge.json').read_bytes())
    groups.update({str(x['seed']):('challenge','occlusion',x['scene']) for x in extra['occlusion']})
    assert len(groups)==56
    return groups


def load(job):
    root = ROI if job=='roinew' else OUT
    folder = root/job
    run = json.loads((folder/'run.json').read_bytes())
    cfg = json.loads((folder/'setup.json').read_bytes())
    fixtures = ROI/'fixtures.json' if job in ('roinew','glimpseold') else OUT/'fixtures.json'
    if job in ('glimpseplain','glimpsecover'):
        fixtures = OUT/'challenge.json'
    if job=='glimpsefix':
        fixtures = OUT/'review.json'
    assert cfg['fixtures']==digest(fixtures)
    assert cfg['protocol']==digest(ROOT/'results/phase10-posture-v1/protocol.json')
    for k,h in cfg['source'].items():
        assert digest(ROOT/'research'/k)==h,k
    assert ('phase109_glimpse.py' in cfg['source'])==(job not in ('roinew','glimpsebase','glimpseplain'))
    assert ('phase109_glimpsereview.py' in cfg['source'])==(job in ('glimpsefix','glimpsecover'))
    with patch.object(core,'OUT',root):
        data = core.load(job,run)
    for r,trace,_ in data.values():
        if int(r['recovered']):
            assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
            assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
            assert not any(int(r[k]) for k in ('collision','drop','unexpected','wrong'))
        if r['fresh']=='1':
            e, = events(trace,'roi_guard')
            assert e['guard']=='clear' and max(float(e[k]) for k in ('pooled_mm','locked_mm'))<=4.5
            assert int(e['peak'])<=1 and events(trace,'precheck')[-1]['allow']=='1'
    return data


def evidence(trace):
    start = events(trace,'glimpse')
    turns = events(trace,'glimpse_turn')
    arrived = events(trace,'glimpse_arrived')
    pairs = events(trace,'glimpse_pair')
    checks = events(trace,'glimpse_check')
    chosen = [x for x in pairs if x['status']=='confirmed']
    assert len(arrived)<=len(turns)<=len(start)<=1
    assert len(chosen)<=len(checks)<=1 and len(pairs)<=7
    result = dict(request=int(bool(start)),turn=len(turns),arrived=len(arrived),attempts=len(pairs),
                  pair_ok=len(chosen))
    if start:
        e, = start
        assert e['tick']=='0'
        result.update(action=e['action'],front=e['front_n'],top=e['top_n'])
    if turns:
        result.update(proposed=turns[0]['angle'])
    if arrived:
        x, = arrived
        gate = [v for v in events(trace,'preview') if v['status']=='clear'][-1]
        assert float(x['min_mm'])>8 and abs(float(gate['angle'])-float(x['angle']))<.01
        assert abs(float(gate['min_mm'])-float(x['min_mm']))<1.e-6
        result.update(actual=x['angle'],min_mm=x['min_mm'],turn_steps=int(x['tick']))
    if chosen:
        e, = checks
        assert e['status']=='continue_checks' and float(e['error_mm'])<=4
        seq = [x for x in events(trace,'evidence') if x['pair']==e['pair'] and x['tick']==e['tick']]
        assert len(seq)==10 and [int(x['frame']) for x in seq]==list(range(80,85))*2
        assert all(x['orphan']=='0' and x['item_count']=='2' and x['cube']==x['other']=='visible'
                   for x in seq)
        assert all(x['cube_confirmed']=='1' for x in seq if int(x['frame'])>=82)
        y = 1000*float(e['pair'])
        assert np.allclose([1000*float(x['shift']) for x in seq],np.repeat([y-43,y+43],5))
        result.update(y1_mm=round(y-43),y2_mm=round(y+43),front_error_mm=e['error_mm'],
                      min_conf=min(float(x['cube_conf']) for x in seq))
        assert result['min_conf']>=.75
        for obj in ('cube','other'):
            pos = np.array([[float(x[obj+'_x']),float(x[obj+'_y'])] for x in seq if int(x['frame'])>=82])
            assert np.linalg.norm(pos[:,None]-pos,axis=2).max()<=.004
    return result


def scores(r):
    ans = {k:int(r[k] or 0) for k in (*KEYS,'wrong','plan','detected')}
    ans['arrival_home'] = int(all(ans[k] for k in ('hold','seated60','home15','home')))
    assert ans['recovered']<=ans['arrival_home']
    return ans


def compare():
    designations = design()
    raw = {k:load(k) for k in ('roinew',*JOBS)}
    fix = raw['glimpsefix']
    assert set(fix)=={str(r['seed']) for r in registry()['uncertain']}
    records = []
    for part,ref,job in [('old','roinew','glimpseold'),('new','glimpsebase','glimpsenew'),
                         ('challenge','glimpseplain','glimpsecover')]:
        assert raw[ref].keys()==raw[job].keys()=={s for s,x in designations.items() if x[0]==part}
        for seed in sorted(raw[ref]):
            a,prior,base_frames = raw[ref][seed]
            v,original,_ = raw[job][seed]
            b,trace,frames = fix.get(seed,raw[job][seed])
            assert a['initial']==b['initial']==v['initial']
            assert a['scene']==b['scene']==v['scene']==designations[seed][2]
            if part!='challenge':
                assert not any(x['kind']=='evidence' and x['tick']=='0' and x['frame']=='2'
                               and x.get('cube')=='uncertain' for x in original) or seed in fix
            row = dict(seed=seed,part=part,group=designations[seed][1],source='glimpsefix' if seed in fix else job,
                base_stop=terminal(a),first_stop=terminal(v),stop=terminal(b),first_strict=v['recovered'],
                stage=b['failure'],base_frames=base_frames,frames=frames,
                same=int(a['sha256']==b['sha256']),push_mm=b['push_mm'],xy_mm=b['xy_mm'],
                base_sim_s=a['sim_s'],sim_s=b['sim_s'],**evidence(trace),**scores(b))
            row.update({'base_'+k:x for k,x in scores(a).items()})
            records.append(row)
    return records


def summary(rows):
    table = []
    for part in ('old','new','challenge'):
        for group in (('all',) if part=='challenge' else ('random','positive','all')):
            subset = [r for r in rows if part==r['part'] and group in (r['group'],'all')]
            row = dict(part=part,group=group,n=len(subset))
            for k in ('request','turn','arrived','pair_ok','same','collision','wrong','drop','unexpected',
                      'base_frames','frames','steps','base_steps'):
                row[k] = sum(r[k] for r in subset)
            for k in ('selected','plan','hold','transfer','fresh','arrival_home','recovered'):
                base = 'base_'+k
                row[base],row[k] = (sum(r[field] for r in subset) for field in (base,k))
                row['gain_'+k] = sum(r[k]>r[base] for r in subset)
                row['loss_'+k] = sum(r[k]<r[base] for r in subset)
                assert row[k]-row[base]==row['gain_'+k]-row['loss_'+k]
            table.append(row)
    return table


def controls():
    data = read(OUT/'glimpsefix/boundary.csv')
    negative = [r for r in data if r['case']!='present']
    assert len(negative)==30 and len({(r['seed'],r['case']) for r in negative})==30
    assert all(r['steps']=='0' for r in data)
    assert len(data)==30+2*len(registry()['uncertain'])
    return dict(n=len(negative),reasons=Counter(x['reason'] for x in negative),
                would_request=sum(int(x['request']) for x in negative),
                selected=sum(int(x['target']) for x in negative))


if __name__=='__main__':
    write(OUT/'diagnosis.csv',diagnose())
    records = compare()
    write(OUT/'paired.csv',records)
    write(OUT/'tasks.csv',summary(records))
    results = {part:{k:Counter(r[k] for r in records if r['part']==part)
                     for k in ('base_stop','first_stop','stop')} for part in ('old','new','challenge')}
    results['boundary'] = controls()
    save(OUT/'stops.json',results)
    print(results)
