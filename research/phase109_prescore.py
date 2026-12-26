"""Paired task checks. Previous failures remain in the denominator."""
from collections import Counter
import json
from unittest.mock import patch
import numpy as np

from phase109_prealloc import OUT,fixture,qualifies,read,write,save
from phase109_prerecord import JOBS,PROBES
from phase109_soloscore import (KEYS as PREVIOUS_KEYS,ROOT,OUT as SOLO,FLOOR,VIEWS,load as previous,
                              design as prior_design,outcome,events,digest)
import phase109_viewscore as core
from phase109_recovery_score import METRICS

KEYS = (*PREVIOUS_KEYS,'qualified','complete','physical','strict','strict_complete','seated_before_home')
REFS = dict(preold='floorold',prepair='floorpair',preprev='floornew',presolo='solobank',
            prenew='prebase')


def design():
    cohorts = prior_design()
    prior = read(SOLO/'paired.csv')
    assert len(prior)==len(cohorts)==87
    for x in prior:
        if x['cohort'] in ('random','positive'):
            cohorts[x['seed']] = 'prev_recovery' if x['request']=='1' else (
                                 'prev_success' if x['recovered']=='1' else 'prev_stop')
    f = json.loads((OUT/'fixtures.json').read_bytes())
    screen = read(OUT/'screen.csv')
    assert f['random']==[fixture(n) for n in range(6011000,6011024,2)]
    assert [int(x['seed']) for x in screen]==list(range(6013000,int(screen[-1]['seed'])+2,2))
    assert all(fixture(int(x['seed']))['scene']==x['scene'] and
               qualifies(x)==int(x['include']) for x in screen)
    assert f['positive']==[fixture(int(x['seed'])) for x in screen if x['include']=='1']
    assert len(f['positive'])==12 and screen[-1]['include']=='1'
    for key in ('seed','scene'):
        hist = {x[key] for job in ('soloold','solopair','soloprev','solonew')
                for x in read(SOLO/job/'trials.csv')}
        hist.update(x[key] for x in read(SOLO/'screen.csv'))
        new = {str(x[key]) for x in screen+f['random']}
        assert len(new)==len(screen)+12 and hist.isdisjoint(new)
    for kind in ('random','positive'):
        cohorts.update({str(x['seed']):kind for x in f[kind]})
    assert len(cohorts)==111
    return cohorts


def load(job):
    folder = OUT/job
    run = json.loads((folder/'run.json').read_bytes())
    expected = METRICS+['sensing.csv']+([] if job=='prebase' else list(PROBES))
    assert set(run['metrics'])==set(expected)
    with patch.object(core,'OUT',OUT):
        data = core.load(job,run)
    cfg = json.loads((folder/'setup.json').read_bytes())
    assert cfg['protocol']==digest(ROOT/'results/phase10-posture-v1/protocol.json')
    if job!='preold':
        source = dict(prepair=VIEWS,preprev=FLOOR,presolo=SOLO).get(job,OUT)
        assert cfg['fixtures']==digest(source/'fixtures.json')
    ref = json.loads((FLOOR/'floorold/setup.json').read_bytes())['source']
    for name,h in ref.items():
        if name!='phase109_floorold.py':
            assert cfg['source'][name]==h
    assert ('phase109_precheck.py' in cfg['source'])==(job!='prebase')
    return data


def terminal(t):
    # reason may contain a resolved retry even when the endpoint was reached.
    if t['stop']=='COMPLETE' and t['recovered']!='1':
        return 'complete_failed_' + '_'.join(k for k in
            ('physical','complete','strict','verified','seated60','home15','home') if t[k]!='1')
    return outcome(t)


def compare(data):
    classes = design()
    pairs = []
    for job,ref in REFS.items():
        assert data[job].keys()==data[ref].keys()
        for seed,(b,tb,n) in sorted(data[job].items()):
            a,ta,na = data[ref][seed]
            assert all(a[k]==b[k] for k in ('initial','group','scene','seed','split','mode','original',
                                  'preclose','hold','selected','transfer','look_sha'))
            assert a['qualified']==b['qualified'] and a['push_mm']==b['push_mm']
            left,right = events(ta,'centered'),events(tb,'centered')
            assert len(left)==len(right)
            for u,v in zip(left,right):
                assert all(u[k]==v[k] for k in ('index','status','center_x','center_y',
                            'hole_mm','raised','coverage','floor'))
            old = events(ta,'floor_decision')
            new = events(tb,'precheck')
            prior = events(tb,'floor_prior')
            assert len(prior)==int(b['transfer'] or 0) and len(new)<=1
            assert not events(ta,'precheck') and not events(tb,'floor_decision')
            row = dict(seed=seed,cohort=classes[seed],job=job,ref=ref,checks=n,base_checks=na,
                       same=int(a['sha256']==b['sha256']),baseline=terminal(a),candidate=terminal(b),
                       base_end=a['stop'],end=b['stop'],reason=b['reason'],veto=b['veto'],
                       base_push_mm=a['push_mm'],push_mm=b['push_mm'],slip_mm=b['slip_mm'],placement_mm=b['placement_mm'],
                       branch='none',base_views=len(old)*8,views=0)
            if new:
                e, = new
                assert e['phase']=='VERIFY_FREE_SPACE' and e['tick']==prior[0]['tick']
                assert e['views']=='8' and float(e['wall_ms'])>0
                assert int(e['prior_veto'])==int(float(right[0]['raised'])>1)
                assert b['fresh']==e['allow'] or (not b['fresh'] and e['allow']=='0')
                if e['branch']=='primary':
                    assert not old and right[-1]['status']=='clear' and a['fresh']=='1'
                    if e['allow']=='1':
                        assert e['prior_veto']=='0' and e['guard']=='clear' and int(e['peak'])<=1
                        assert max(float(e['pooled_mm']),float(e['locked_mm']))<=4.5
                else:
                    f, = old
                    assert all(float(x['hole_mm'])>4.5 for x in right) and len(right)==2
                    assert e['branch']=='recovery' and e['guard']==f['status']
                    assert e['action']==f['action'] and e['tick']==f['tick']
                row.update(branch=e['branch'],views=int(e['views']),guard=e['guard'],
                           wall_ms=float(e['wall_ms']),base_ms=float(old[0]['wall_ms']) if old else 0,
                           prior_veto=e['prior_veto'],peak=e.get('peak'),pooled=e['pooled'],
                           locked_mm=e.get('locked_mm'),pooled_mm=e.get('pooled_mm'),tick=e['tick'])
                if e['allow']=='0':
                    assert all(not int(b[k] or 0) for k in ('lower','opened','recovered'))
            else:
                assert not old and not int(a['fresh'] or 0) and row['same']
            for suffix,trial in [('base_',a),('',b)]:
                assert all(trial[k] in ('0','1') for k in ('collision','drop','unexpected'))
                if trial['recovered']=='1':
                    assert all(trial[k]=='1' for k in ('transfer','fresh','lower','opened','seated_before_home'))
                    assert float(trial['peak_pad_n'])<=12 and float(trial['peak_load_n'])<=3
                    assert float(trial['rest_error'])<=.01 and float(trial['rest_speed'])<=.02
                row.update({suffix+k:int(trial[k] or 0) for k in KEYS})
            assert row['fresh']<=row['base_fresh']
            pairs.append(row)
    assert len(pairs)==111 and set(classes)=={x['seed'] for x in pairs}
    return pairs


def summarize(pairs):
    totals,stops = [],{}
    for key in (*sorted({x['cohort'] for x in pairs}),'prior','new','all'):
        isnew = lambda x:x['job']=='prenew'
        group = [x for x in pairs if key in ('all',x['cohort'],'new' if isnew(x) else 'prior')]
        fields = ('same','checks','base_checks','base_views','views',*KEYS,*['base_'+k for k in KEYS])
        totals.append(dict(group=key,n=len(group),**{k:sum(x[k] for x in group) for k in fields},
                     lost=sum(x['recovered']<x['base_recovered'] for x in group),
                     gained=sum(x['recovered']>x['base_recovered'] for x in group),
                     false_stop=sum(x['fresh']<x['base_fresh'] for x in group)))
        stops[key] = {k:dict(Counter(x[k] for x in group)) for k in ('baseline','candidate')}
    timing = []
    for part in ('prior','new','all'):
        for branch in ('primary','recovery','all'):
            rows = [r for r in pairs if r['views'] and part in ('all','new' if r['job']=='prenew' else 'prior')
                    and branch in ('all',r['branch'])]
            if rows:
                values = {}
                for field in ('base_ms','wall_ms'):
                    a = [r[field] for r in rows]
                    for name,v in zip(('mean','median','p95','max'),(np.mean(a),*np.percentile(a,[50,95,100]))):
                        values[field+'_'+name] = float(v)
                timing.append(dict(part=part,branch=branch,n=len(rows),**values))
    write(OUT/'timing.csv',timing)
    write(OUT/'paired.csv',pairs)
    write(OUT/'totals.csv',totals)
    save(OUT/'stops.json',stops)
    return totals


if __name__=='__main__':
    data = previous()
    data.update({k:load(k) for k in JOBS})
    for x in summarize(compare(data)):
        print(*(x[k] for k in ('group','n','same','base_recovered','recovered','false_stop')))
