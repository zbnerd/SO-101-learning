"""Reconcile both policies and all stages, including blocked and unattempted views."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
from phase109_flooralloc import OUT,VIEWS,FIRST,fixture,qualifies,read,write,save
from phase109_floor import ANGLES,pose
from phase109_book import digest
import phase109_recovery_score as parent
import phase109_viewscore as previous

JOBS = ('floorbase','floorold','floorpair','floornew')
TARGETS = ('5971010','5973066')
COLS = ('selected','hold','transfer','fresh','lower','opened','verified','seated60','home15',
        'home','recovered','collision','unexpected','drop','steps')


def design():
    groups = {}
    for row in read(VIEWS/'paired.csv'):
        seed = row['seed']
        cls = ('focus' if seed in TARGETS else 'success' if row['recovered']=='1'
               else 'other_floor' if row['outcome']=='no_free_patch' else 'other_stop')
        groups[seed] = cls
    assert Counter(groups.values())==dict(focus=2,success=18,other_floor=1,other_stop=18)
    fixtures = json.loads((OUT/'fixtures.json').read_bytes())
    assert fixtures['random']==[fixture(s) for s in range(5981000,5981024,2)]
    rows = read(OUT/'screen.csv')
    assert [int(x['seed']) for x in rows]==list(range(5983000,int(rows[-1]['seed'])+2,2))
    for row in rows:
        assert row['scene']==fixture(int(row['seed']))['scene']
        assert int(row['include'])==qualifies(row)
    assert rows[-1]['include']=='1'
    assert fixtures['positive']==[fixture(int(x['seed'])) for x in rows if x['include']=='1']
    for k in ('seed','scene'):
        old = {x[k] for fn in (FIRST/'first19.csv',FIRST/'alloc.csv',VIEWS/'screen.csv',
                                VIEWS/'viewnew/trials.csv') for x in read(fn)}
        keys = {str(x[k]) for x in rows+fixtures['random']}
        assert len(keys)==len(rows)+12 and keys.isdisjoint(old)
    for label in ('random','positive'):
        assert len(fixtures[label])==12
        groups.update({str(x['seed']):label for x in fixtures[label]})
    assert len(groups)==63
    return groups


def load_all():
    prior = {r['id'].split('-')[-1]:r for r in json.loads((VIEWS/'runs.json').read_bytes())}
    data = {k:previous.load(k,prior[k]) for k in ('viewpair','viewnew')}
    runs = json.loads((OUT/'runs.json').read_bytes())
    reference = json.loads((VIEWS/'viewnew/setup.json').read_bytes())['source']
    for job,run in zip(JOBS,runs,strict=True):
        with patch.object(previous,'OUT',OUT):
            data[job] = previous.load(job,run)
        setup = json.loads((OUT/job/'setup.json').read_bytes())
        for name,h in reference.items():
            if name not in ('phase109_viewbase.py','phase109_viewnew.py'):
                assert setup['source'][name]==h,name
        if job!='floorold':
            root = VIEWS if job=='floorpair' else OUT
            assert setup['fixtures']==digest(root/'fixtures.json')
        assert (job=='floorbase')==('phase109_floor.py' not in setup['source'])
        assert setup['protocol']==digest(OUT.parent/'phase10-posture-v1/protocol.json')
    for old,new,n in (('viewpair','floorold',19),('viewnew','floorpair',20),('floorbase','floornew',24)):
        assert data[old].keys()==data[new].keys() and len(data[new])==n
    return data


def events(trace,kind):
    return [x for x in trace if x['kind']==kind]


def candidate_rows(seed,trace,base,trial):
    """Nine configurations per scene. No imagined success on missed or skipped paths."""
    choices = events(trace,'floor_grid')
    names = [str(x) for x in ANGLES]+['all']
    chosen = events(trace,'floor_decision')
    if not chosen:
        assert not choices
        for name in names:
            yield dict(seed=seed,camera=name,status='not_run',used=0)
        return
    decision, = chosen
    assert len(choices)==10 and [x['camera'] for x in choices]==['original']+names
    assert decision['phase']=='VERIFY_FREE_SPACE' and decision['index']=='12'
    assert base['reason']=='no_free_patch' and base['transfer']=='1'
    assert int(decision['tick'])==int(base['steps'])
    side = int(decision['side'])
    assert side in (-1,1)
    all_d = []
    passing = []
    for x in choices:
        assert x['index']=='12' and x['tick']==decision['tick']
        d = np.fromstring(x['grid_um'],sep=' ')
        assert d.shape==(289,) and d.min()>=0
        assert abs(d.max()-1000*float(x['locked_mm']))<=.50001
        # The persisted micrometre grid is rounded. Decisions use unrounded doubles.
        assert sum(d>4500)<=int(x['unseen'])<=sum(d>=4500)
        all_d.append(d)
        name = x['camera']
        eligible = int(x['eligible'])
        if eligible:
            assert x['free']=='1' and max(float(x[k]) for k in ('hole_mm','locked_mm'))<=4.5
            assert x['unseen']=='0' and max(int(x[k]) for k in ('raised','raised_locked'))<=1
            assert float(x['coverage'])>=.93 and float(x['delta_mm'])<=4
            passing.append(name)
        used = int(x['used'])
        assert used==int(name==decision['action'])
        if used:
            assert eligible and trial['fresh']=='1'
        xyz = {} if name in ('original','all') else dict(zip(('x_mm','y_mm','z_mm'),
                                np.round(1000*pose(int(name),side)[0],4)))
        yield dict(seed=seed,camera=name,status='baseline' if name=='original' else
                   'pass' if eligible else 'veto',used=used,side=side,**xyz,
                   **{k:x[k] for k in ('hole_mm','locked_mm','unseen','worst_x_mm','worst_y_mm',
                        'raised','raised_locked','coverage','delta_mm','points','free','grid_um')})
    assert np.all(np.array(all_d[1:])<=all_d[0])
    assert np.array_equal(all_d[-1],np.min(all_d[1:-1],axis=0))
    if decision['status']=='clear':
        assert decision['action']==passing[0] and sum(int(x['used']) for x in choices)==1
    else:
        assert not decision['action'] and trial['reason']=='no_free_patch' and trial['lower']=='0'


def outcome(trial):
    # FSM retains the original retry reason on COMPLETE.
    return 'COMPLETE' if trial['recovered']=='1' else trial['reason'] or trial['stop']


def compare(data):
    groups = design()
    pairs,views,checks = [],[],[]
    for seed,group in groups.items():
        old,new = (('viewpair','floorold') if seed in data['viewpair'] else
                   ('viewnew','floorpair') if seed in data['viewnew'] else ('floorbase','floornew'))
        a,ta,na = data[old][seed]
        b,tb,nb = data[new][seed]
        same = int(a['sha256']==b['sha256'])
        assert all(a[k]==b[k] for k in ('initial','group','scene','seed','split','mode','original',
                                        'preclose','hold','selected','transfer','look_sha'))
        original = events(ta,'centered')
        current = events(tb,'centered')
        assert len(original)==len(current)
        for u,v in zip(original,current):
            keys = ('index','status','center_x','center_y','x','y','hole_mm','raised','seen','coverage')
            assert all(u.get(k,'')==v.get(k,'') for k in keys)
            checks.append(dict(seed=seed,**{k:v.get(k,'') for k in keys}))
        options = list(candidate_rows(seed,tb,a,b))
        views.extend(options)
        decision = events(tb,'floor_decision')
        active = [x for x in options if x['used']]
        passing = [x for x in options if x['status']=='pass' and x['camera']!='all']
        if not active:
            assert same and a['reason']==b['reason'] and a['recovered']==b['recovered'],seed
        if decision:
            assert len(original)==2 and all(float(x['hole_mm'])>4.5 for x in original)
            assert [x['index'] for x in original]==['2','12']
            assert all(float(x['coverage'])>=.93 and float(x['delta_mm'])<=4
                       and int(x['raised'])<=1 for x in original)
            assert abs(float(original[-1]['hole_mm'])-float(options[0]['locked_mm']))<1e-8
        for trial in (a,b):
            assert all(trial[k] in ('0','1') for k in ('collision','drop','unexpected'))
        if b['recovered']=='1':
            assert all(b[k]=='1' for k in ('selected','transfer','lower','opened','fresh','seated_before_home'))
            assert float(b['rest_error'])<=.01 and float(b['rest_speed'])<=.02
            assert float(b['peak_pad_n'])<=12 and float(b['peak_load_n'])<=3
            assert all(int(b[k])==0 for k in ('collision','wrong','drop','unexpected'))
        row = dict(seed=seed,group=group,source=old,job=new,baseline=outcome(a),outcome=outcome(b),
                   before_reason=a['reason'],reason=b['reason'],before_checks=na,checks=nb,same_trajectory=same,
                   elapsed_s=float(b['sim_s']),residual_mm=b.get('live_mm',''),
                   requested=len(decision),activated=len(active),single_pass=len(passing),
                   before_mm=original[-1]['hole_mm'] if original else '',
                   camera=active[0]['camera'] if active else '',
                   measured_mm=active[0]['hole_mm'] if active else '',
                   fixed_mm=active[0]['locked_mm'] if active else '',
                   floor_ms=decision[0]['wall_ms'] if decision else '',
                   status=decision[0]['status'] if decision else 'not_run')
        for prefix,trial in (('before_',a),('',b)):
            row.update({prefix+k:int(trial[k] or 0) for k in COLS})
        pairs.append(row)
    cohorts = {k:[k] for k in dict.fromkeys(groups.values())}
    cohorts.update(prior=['focus','other_floor','other_stop','success'],new=['random','positive'])
    totals,stops = [],{}
    for name,labels in cohorts.items():
        subset = [x for x in pairs if x['group'] in labels]
        keys = ['requested','activated','same_trajectory','before_checks','checks',
                *COLS,*['before_'+k for k in COLS]]
        totals.append(dict(group=name,n=len(subset),**{k:sum(x[k] for x in subset) for k in keys},
             gained=sum(x['recovered']>x['before_recovered'] for x in subset),
             lost=sum(x['recovered']<x['before_recovered'] for x in subset)))
        stops[name] = {k:dict(Counter(x[k] for x in subset)) for k in ('baseline','outcome')}
    write(OUT/'paired.csv',pairs)
    write(OUT/'cameras.csv',views)
    write(OUT/'original.csv',checks)
    write(OUT/'totals.csv',totals)
    save(OUT/'stops.json',stops)
    return pairs,totals


if __name__=='__main__':
    if len(sys.argv)>1:
        with patch.object(parent,'OUT',OUT):
            save(OUT/'runs.json',[parent.import_run(Path(sys.argv[1]),job,1) for job in JOBS])
    paired,totals = compare(load_all())
    for r in totals:
        print(*(r[k] for k in ('group','n','requested','activated','before_recovered','recovered')))
