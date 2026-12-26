"""Independent paired scoring, including all failures. No simulator truth enters Joint."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase109_recovery_score as parent
from phase109_book import bundle,digest
from phase109_viewgrid import FIRST,OUT,read,write
from phase109_viewalloc import fixture,save

JOBS = ('viewbase','viewpair','viewnew')
EPISODES = ('firstobs',)+JOBS
KEYS = ('selected','hold','seated60','verified','home15','home','recovered','collision',
        'unexpected','drop','wrong','issued','steps','n_choices','recontact')


def design():
    frozen = json.loads((OUT/'fixtures.json').read_bytes())
    assert frozen['random']==[fixture(seed) for seed in range(5971000,5971024,2)]
    screened = read(OUT/'screen.csv')
    assert [int(x['seed']) for x in screened]==list(range(5973000,int(screened[-1]['seed'])+2,2))
    for r in screened:
        assert r['scene']==fixture(int(r['seed']))['scene']
        ok = (r['gate']=='continue_checks' and r['count']=='2' and r['orphan']=='0'
              and max(int(r[k]) for k in ('large_high','small_high'))>0)
        assert ok==bool(int(r['include']))
    picked = [fixture(int(x['seed'])) for x in screened if x['include']=='1']
    assert len(picked)==8 and frozen['occlusion']==picked and screened[-1]['include']=='1'
    prev = read(FIRST/'paired.csv')
    cohorts = {r['seed']:('focus' if r['reason']=='target_scene' else
              'success' if r['success']=='1' else 'veto') for r in prev}
    assert Counter(cohorts.values())==dict(success=13,focus=2,veto=4)
    for key in ('seed','scene'):
        used = {v[key] for file in ('first19.csv','alloc.csv') for v in read(FIRST/file)}
        keys = {str(x[key]) for group in frozen.values() for x in group}
        assert len(keys)==20 and used.isdisjoint(keys)
    for cohort,rows in frozen.items():
        for r in rows:
            cohorts[str(r['seed'])] = cohort
    return cohorts


def load(job,run):
    folder = FIRST/job if job=='firstobs' else OUT/job
    assert run['id'].endswith('-'+job) and run['version']==1 and run['status']=='COMPLETE'
    assert run['private'] and not run['internet'] and run['device']=='CPU'
    assert sha256(bundle(job)).hexdigest()==run['bundle']
    for name,h in run['metrics'].items():
        assert digest(folder/name)==h
    setting = json.loads((folder/'setup.json').read_bytes())
    assert (setting['substeps'],setting['hz'],setting['horizon'])==(20,30,900)
    if job in ('viewnew','viewbase'):
        assert digest(OUT/'fixtures.json')==setting['fixtures']
    for name in ('proof.json','mounts.json','offsets.csv'):
        assert digest(folder/name)==digest(FIRST/'firstobs'/name)
    results = {}
    data = {k:read(folder/(k+'.csv')) for k in ('sensing','stages','receipts','trials','options')}
    assert len(data['trials'])==len(data['receipts'])==len(setting['cases'])
    assert sorted(setting['cases'])==sorted([int(r['seed']),r['mode']] for r in data['trials'])
    for r in data['trials']:
        seed = r['seed']
        assert seed not in results
        def logs(key):
            return [s for s in data[key] if s['original']==r['original']]
        rec, = logs('receipts')
        assert rec['samples']==r['steps'] and rec['exact']==rec['comparisons']
        assert int(r['steps'])<=18000 and int(r['frames'])==int(r['steps'])//20
        assert r['states']=='|'.join(x['state'] for x in logs('stages'))
        assert int(r['n_choices'])==len({x['choice'] for x in logs('options')})
        assert int(r['recovered'])==int(all(r[k]=='1' for k in
             ('verified','home','hold','placed','seated60','home15','complete','strict_complete','strict')))
        if int(r['recovered']):
            assert r['stop']=='COMPLETE' and not r['veto'] and float(r['live_mm'])>0
        results[seed] = r,logs('sensing'),int(rec['exact'])
    return results


def inspect_views(trace):
    def events(kind):
        return [x for x in trace if x['kind']==kind]
    requested = events('request')
    arrived = events('arrived')
    pairs = events('pair')
    passed = [x for x in pairs if x['status']=='confirmed']
    recheck = events('recheck')
    assert len(recheck)<=len(passed)<=len(arrived)<=len(requested)<=1
    out = dict(requested=len(requested),arrived=len(arrived),attempts=len(pairs),confirmed=len(passed))
    if requested:
        assert requested[0]['tick']=='0'
        out.update(goal_rad=requested[0]['angle'],origin_y_mm=1000*float(requested[0]['shift']))
    if arrived:
        a = arrived[0]
        # Original Observer may approve a shorter or opposite clear turn. Check the
        # executed endpoint against its approved preview, not against the proposal.
        chosen = [x for x in events('decision') if x['action']=='arm_choice']
        approved = [x for x in events('preview') if x['status']=='clear']
        assert approved and float(a['min_mm'])>8
        endpoint = float(approved[-1]['angle'])
        expected = float(chosen[-1]['angle'] if chosen else out['goal_rad'])
        assert abs(endpoint-expected)<1e-7 and abs(float(a['angle'])-endpoint)<.01
        assert abs(float(approved[-1]['min_mm'])-float(a['min_mm']))<1e-7
        out.update(approved_rad=endpoint,actual_rad=a['angle'],look_ticks=int(a['tick']),min_mm=float(a['min_mm']))
    if passed:
        x, = passed
        frames = [v for v in events('evidence') if v['pair']==x['pair']]
        assert len(frames)==10
        assert all(v['orphan']=='0' and v['cube']==v['other']=='visible' and
                   v['item_count']=='2' and v['tick']==a['tick'] for v in frames)
        assert all(v['cube_confirmed']=='1' for v in frames if int(v['frame'])>=82)
        assert [int(v['frame']) for v in frames]==list(range(80,85))*2
        shifts = [1000*float(v['shift']) for v in frames]
        assert np.allclose(shifts,np.repeat([1000*float(x['pair'])+d for d in (-43,43)],5))
        close = [v for v in frames if int(v['frame'])>=82]
        for name in ('cube','other'):
            xy = np.array([[float(v[name+'_x']),float(v[name+'_y'])] for v in close])
            drift = 1000*np.linalg.norm(xy[:,None]-xy,axis=2).max()
            prob = min(float(v[name+'_conf']) for v in frames)
            assert drift<=4 and prob>=.75
            out.update({name+'_spread_mm':drift,name+'_min_conf':prob})
        out.update(y1_mm=round(shifts[0]),y2_mm=round(shifts[-1]),pair_ms=float(x['wall_ms']))
        if recheck:
            out.update(shoulder=recheck[0]['status'],upper_mm=recheck[0]['home_upper_mm'])
    return out


def camera_ledger(trial,trace):
    """Distinguish a failed pair from an untested one. No inference for the skipped views."""
    k = next((i for i,x in enumerate(trace) if x['kind']=='arrived'),None)
    history = trace[k+1:] if k is not None else []
    decisions = [v['status'] for v in history if v['kind']=='decision'
                 and v['action']=='confirmation' and v['phase']=='OBSERVE']
    pairs = [x for x in history if x['kind']=='pair']
    # An orphan aborts the whole request before the pair callback returns.
    interrupted = trial['reason']=='retain_unknown'
    assert len(decisions)==len(pairs)+int(interrupted)
    for i,mm in enumerate((-130,-105,0,105,130)):
        frames = [x for x in history if x['kind']=='evidence' and x['pair']
                  and round(float(x['pair'])*1000)==mm]
        if i<len(pairs):
            assert mm==round(1000*float(pairs[i]['pair']))
            why = decisions[i]
            assert (why=='confirmed')==(pairs[i]['status']=='confirmed')
        elif i==len(pairs) and interrupted:
            why = 'retain_unknown'
            assert any(int(x['orphan']) for x in frames)
        else:
            assert not frames
            why = 'not_run'
        yield dict(seed=trial['seed'],order=i+1,center_mm=mm,y1_mm=mm-43,y2_mm=mm+43,
                   outcome=why,images=len(frames),
                   orphan=sum(int(x['orphan']) for x in frames) if frames else None)


def compare():
    cohorts = design()
    previous, = json.loads((FIRST/'runs.json').read_bytes())
    runs = json.loads((OUT/'runs.json').read_bytes())
    all_data = {k:load(k,v) for k,v in zip(EPISODES,[previous,*runs],strict=True)}
    assert all_data['firstobs'].keys()==all_data['viewpair'].keys()
    assert all_data['viewnew'].keys()==all_data['viewbase'].keys()
    assert len(all_data['viewnew'])==20 and len(all_data['viewpair'])==19
    pairs,attempts,cameras = [],[],[]
    for seed,cohort in sorted(cohorts.items()):
        old,new = ('firstobs','viewpair') if seed in all_data['firstobs'] else ('viewbase','viewnew')
        a,_,n = all_data[old][seed]
        b,trace,m = all_data[new][seed]
        assert all(a[k]==b[k] for k in ('initial','group','seed','scene','original','mode','split'))
        view = inspect_views(trace)
        cameras.extend(camera_ledger(b,trace))
        if view['requested']:
            for r in trace:
                if r['kind'] in ('request','preview','arrived','pair','recheck','decision','evidence','target','object'):
                    attempts.append(dict(seed=seed,**{k:v for k,v in r.items() if v!=''}))
        if view['arrived'] and not view['confirmed']:
            assert b['issued']=='0' and b['recovered']=='0'
        match = int(a['sha256']==b['sha256'])
        if not view['requested']:
            assert match and a['reason']==b['reason'] and a['recovered']==b['recovered']
        row = dict(seed=seed,cohort=cohort,baseline=a['reason'] or a['stop'],outcome=b['reason'] or b['stop'],
                   same_trajectory=match,baseline_frames_checked=n,frames_checked=m,**view)
        for prefix,r in (('before_',a),('',b)):
            row.update({prefix+k:int(r[k] or 0) for k in KEYS})
        pairs.append(row)
    assert len({r['seed'] for r in pairs})==39
    write(OUT/'paired.csv',pairs)
    write(OUT/'attempts.csv',attempts)
    write(OUT/'cameras.csv',cameras)
    groups = {'success':['success'],'focus':['focus'],'veto':['veto'],'prior':['success','focus','veto'],
              'random':['random'],'occlusion':['occlusion'],'new':['random','occlusion']}
    totals = []
    for cohort,labels in groups.items():
        rows = [r for r in pairs if r['cohort'] in labels]
        totals.append(dict(cohort=cohort,n=len(rows),
             **{k:sum(r[k] for r in rows) for k in ('requested','arrived','confirmed','same_trajectory',
                 'baseline_frames_checked','frames_checked',*KEYS,*['before_'+k for k in KEYS])},
             gained=sum(r['recovered']>r['before_recovered'] for r in rows),
             lost=sum(r['recovered']<r['before_recovered'] for r in rows)))
    write(OUT/'totals.csv',totals)
    summary = {k:dict(Counter(x['outcome'] for x in pairs if x['cohort'] in groups[k])) for k in groups}
    save(OUT/'outcomes.json',summary)
    return pairs,totals


if __name__=='__main__':
    if len(sys.argv)>1:
        with patch.object(parent,'OUT',OUT):
            save(OUT/'runs.json',[parent.import_run(Path(sys.argv[1]),k,1) for k in JOBS])
    pairs,totals = compare()
    for r in totals:
        print(r['cohort'],r['n'],r['before_selected'],r['selected'],r['before_recovered'],r['recovered'])
