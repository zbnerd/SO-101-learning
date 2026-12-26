"""Independent paired audit of the one-camera and eight-camera task runs."""
from collections import Counter
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np

from phase109_soloalloc import OUT,ROOT,FIRST,VIEWS,fixture,qualifies,read,write,save
from phase109_solorecord import JOBS,bundle,digest
from phase109_floorscore import OUT as FLOOR,events,previous,outcome
from phase109_recovery_score import METRICS

SOURCES = dict(soloold='floorold',solopair='floorpair',soloprev='floornew',solonew='solobank')
KEYS = ('selected','hold','transfer','fresh','lower','opened','verified','seated60',
        'home15','home','recovered','collision','unexpected','drop','steps')


def design():
    prior = read(FLOOR/'paired.csv')
    labels = {x['seed']:('recovered' if x['activated']=='1' else 'success'
              if x['recovered']=='1' else 'stop') for x in prior}
    assert Counter(labels.values())==dict(recovered=11,success=21,stop=31)
    f = json.loads((OUT/'fixtures.json').read_bytes())
    assert f['random']==[fixture(x) for x in range(5991000,5991024,2)]
    screen = read(OUT/'screen.csv')
    assert [int(x['seed']) for x in screen]==list(range(5993000,int(screen[-1]['seed'])+2,2))
    for row in screen:
        assert row['scene']==fixture(int(row['seed']))['scene']
        assert int(row['include'])==qualifies(row)
    assert f['positive']==[fixture(int(x['seed'])) for x in screen if x['include']=='1']
    assert len(f['positive'])==12 and screen[-1]['include']=='1'
    for k in ('seed','scene'):
        old = {x[k] for fn in (FIRST/'first19.csv',FIRST/'alloc.csv',VIEWS/'screen.csv',
                  VIEWS/'viewnew/trials.csv',FLOOR/'screen.csv',FLOOR/'floornew/trials.csv')
               for x in read(fn)}
        keys = {str(x[k]) for x in screen+f['random']}
        assert len(keys)==len(screen)+12 and keys.isdisjoint(old)
    for key in ('random','positive'):
        labels.update({str(x['seed']):key for x in f[key]})
    assert len(labels)==87
    return labels


def load():
    data = {}
    runs = {x['id'].split('-')[-1]:x for x in json.loads((FLOOR/'runs.json').read_bytes())}
    reference = json.loads((FLOOR/'floorold/setup.json').read_bytes())['source']
    for job in [*JOBS,'floorold','floorpair','floornew']:
        folder = OUT if job in JOBS else FLOOR
        run = json.loads((OUT/job/'run.json').read_bytes()) if job in JOBS else runs[job]
        assert set(run['metrics'])==set(METRICS+['sensing.csv'])
        with patch.object(previous,'OUT',folder):
            data[job] = previous.load(job,run)
        setting = json.loads((folder/job/'setup.json').read_bytes())
        assert setting['protocol']==digest(ROOT/'results/phase10-posture-v1/protocol.json')
        if 'fixtures' in setting:
            source = (VIEWS if job.endswith('pair') else OUT if job in ('solobank','solonew') else FLOOR)
            assert setting['fixtures']==digest(source/'fixtures.json')
        for name,h in reference.items():
            if name!='phase109_floorold.py':
                assert setting['source'][name]==h,name
        for name in ('phase109_occlude.py','phase109_soloobstacle.py','phase109_soloscore.py'):
            assert name not in setting['source']
    return data


def compare(data):
    groups = design()
    pairs = []
    for job,ref in SOURCES.items():
        assert data[ref].keys()==data[job].keys()
        for seed,(b,tb,nb) in sorted(data[job].items()):
            a,ta,na = data[ref][seed]
            assert all(a[k]==b[k] for k in ('initial','group','scene','seed','split','mode','original',
                                  'preclose','hold','selected','transfer','look_sha'))
            left,right = events(ta,'centered'),events(tb,'centered')
            assert len(left)==len(right)
            for u,v in zip(left,right):
                assert all(u[k]==v[k] for k in ('index','status','center_x','center_y','hole_mm','raised','coverage'))
            one = events(tb,'solo')
            eight = events(ta,'floor_decision')
            assert len(one)==len(eight)<=1
            assert not events(tb,'floor_decision') and not events(ta,'solo')
            same = int(a['sha256']==b['sha256'])
            assert len(events(tb,'floor_prior'))==int(b['transfer'] or 0)
            row = dict(seed=seed,cohort=groups[seed],job=job,ref=ref,request=len(one),same=same,
                       eight=outcome(a),single=outcome(b),before_checks=na,checks=nb,
                       before_reason=a['reason'],reason=b['reason'])
            if one:
                e,s = eight[0],one[0]
                assert e['tick']==s['tick'] and e['phase']==s['phase']=='VERIFY_FREE_SPACE'
                assert s['index']=='12' and s['camera']=='90' and s['side']=='1'
                assert len(left)==2 and all(float(x['hole_mm'])>4.5 for x in left)
                first, = [u for u in events(ta,'floor_grid') if u['camera']=='90']
                if e['side']=='1':
                    assert all(s[k]==first[k] for k in ('hole_mm','raised','locked_mm','grid_um'))
                if s['used']=='1':
                    assert max(float(s['hole_mm']),float(s['locked_mm']))<=4.5
                    assert max(int(s['raised']),int(s['raised_locked']))<=1
                else:
                    assert b['reason']=='no_free_patch' and b['lower']=='0'
                row.update(eight_angle=e['action'],eight_side=e['side'],single_status=s['status'],
                           original_mm=left[-1]['hole_mm'],fixed_mm=s['locked_mm'],measured_mm=s['hole_mm'],
                           eight_ms=e['wall_ms'],single_ms=s['wall_ms'])
            else:
                assert same and outcome(a)==outcome(b)
            for prefix,trial in (('before_',a),('',b)):
                for k in ('collision','unexpected','drop'):
                    assert trial[k] in ('0','1')
                if trial['recovered']=='1':
                    assert float(trial['peak_pad_n'])<=12 and float(trial['peak_load_n'])<=3
                    assert all(trial[k]=='1' for k in ('fresh','transfer','lower','opened','seated_before_home'))
                    assert float(trial['rest_error'])<=.01 and float(trial['rest_speed'])<=.02
                row.update({prefix+k:int(trial[k] or 0) for k in KEYS})
            pairs.append(row)
    assert len(pairs)==len(groups)==len({x['seed'] for x in pairs})
    labels = {k:[k] for k in ('success','recovered','stop','random','positive')}
    labels.update(prior=['success','recovered','stop'],new=['random','positive'])
    totals,stops = [],{}
    for label,keys in labels.items():
        part = [x for x in pairs if x['cohort'] in keys]
        sums = ('request','same','checks','before_checks',*KEYS,*['before_'+k for k in KEYS])
        totals.append(dict(cohort=label,n=len(part),**{k:sum(x[k] for x in part) for k in sums},
                     lost=sum(x['recovered']<x['before_recovered'] for x in part),
                     gained=sum(x['recovered']>x['before_recovered'] for x in part)))
        stops[label] = {k:dict(Counter(x[k] for x in part)) for k in ('eight','single')}
    write(OUT/'paired.csv',pairs)
    write(OUT/'totals.csv',totals)
    save(OUT/'stops.json',stops)
    return totals


if __name__=='__main__':
    for r in compare(load()):
        print(*(r[k] for k in ('cohort','n','request','same','before_recovered','recovered')))
