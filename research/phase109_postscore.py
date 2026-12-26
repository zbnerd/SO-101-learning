"""Join frozen runs by (scene, treatment), verify safety evidence and bound shoulder clearance."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import json
import sys
import numpy as np

import phase109_recovery_score as previous
from phase109_recovery_score import read, write, save, digest, bundle
from phase109_postalloc import protocol
from phase109_shoulder import OUT, bound, clearance

JOBS = dict(postbase=2,postx=2,posty=2,posture=1,postcontrol=1)
CONTROL = ('x-stock-normal','y-stock-normal','all-stock-raised')
KEY = ('original','mode')
FIELDS = ('plan','issued','bilateral','hold','transfer','verified','seated60','home15','home',
          'recovered','collision','unexpected','drop','veto','failure','reason','stop','sim_s','live_mm')


def key(r):
    return tuple(r[k] for k in KEY)


def load():
    spec = json.loads((OUT/'protocol.json').read_bytes())
    assert protocol()==spec
    pilot = {s['seed']:dict(s,split='diagnostic') for s in spec['pilot']}
    prior = {int(r['seed']):r for r in read(previous.OUT/'settle/trials.csv')}
    assert len(prior)==7 and len(pilot)==12 and not pilot.keys() & prior.keys()
    assert {s for s,r in prior.items() if not int(r['recovered'])}==set(spec['blocked'])
    expected = {(s,m) for s in [*prior,*pilot] for m in spec['paired']}
    expected.update((s,m) for s in spec['blocked'] for m in spec['factorial'])
    expected.update((s,m) for s in prior if s not in spec['blocked'] for m in CONTROL)
    runs = json.loads((OUT/'runs.json').read_bytes())
    rows = {}
    assert {x['id'].split('-')[-1]:x['version'] for x in runs}==JOBS
    for run in runs:
        job = run['id'].split('-')[-1]
        d = OUT/job
        assert sha256(bundle(job)).hexdigest()==run['bundle']
        assert all(digest(d/k)==v for k,v in run['metrics'].items())
        setup = json.loads((d/'setup.json').read_bytes())
        assert setup['protocol']==digest(OUT/'protocol.json')
        assert (setup['hz'],setup['substeps'],setup['horizon'])==(30,20,900)
        trials = read(d/'trials.csv')
        assert sorted(setup['cases'])==sorted([int(r['seed']),r['mode']] for r in trials)
        aux = {k:read(d/(k+'.csv')) for k in ('options','receipts','returns','stages','sensing')}
        keys = set(map(key,trials))
        assert len(keys)==len(trials) and all(set(map(key,a))<=keys for a in aux.values())
        for r in trials:
            seed,mode = int(r['seed']),r['mode']
            assert (seed,mode) not in rows
            ref = (prior|pilot)[seed]
            assert all(ref[k]==r[k] for k in ('group','scene','split'))
            if seed in prior:
                assert ref['original']==r['original'] and ref['initial']==r['initial']
                if mode==spec['paired'][0]:
                    assert all(r[k]==ref[k] for k in ('look_sha','steps','stop','reason','recovered'))
            rows[seed,mode] = (dict(r,job=job),
                              {k:[x for x in a if key(x)==key(r)] for k,a in aux.items()})
    assert set(rows)==expected and len(rows)==92
    for x in read(OUT/'interrupted.csv'):
        assert x['included']=='0'
        rep = rows[int(x['original'].split('_')[1]),x['mode']][0]
        assert rep['original']==x['original'] and rep['stop']==x['stop']
    for k in ('scene','initial'):
        assert len({r[k] for r,_ in rows.values()})==19
        for seed in prior|pilot:
            assert len({r[k] for (s,_),(r,_) in rows.items() if seed==s})==1
    return spec,rows


def evaluate(r,aux,spec):
    receipt, = aux['receipts']
    assert receipt['samples']==r['steps'] and receipt['comparisons']==receipt['exact']
    assert 0<=int(r['steps'])<=18000 and int(r['frames'])==int(r['steps'])//20
    assert '|'.join(x['state'] for x in aux['stages'])==r['states']
    assert len(set(x['choice'] for x in aux['options']))==int(r['n_choices'])
    assert int(r['recovered'])==int(all(r[k]=='1' for k in
        ('hold','placed','seated60','verified','home15','home','strict','complete','strict_complete')))
    if int(r['recovered']):
        assert r['stop']=='COMPLETE' and not r['veto']
        assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
        assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
        assert not any(int(r[x]) for x in ('collision','unexpected','drop'))
        assert float(r['live_mm'])>0 and int(r['live_checks'])>0
        assert any(x['status']=='clear' and float(x['clearance_mm'])>0 for x in aux['returns'])
    def select(kind):
        return [x for x in aux['sensing'] if x['kind']==kind]
    axis,jaw,profile = r['mode'].split('-')
    choices = select('choice')
    assert len(choices)==int(r['n_choices'])
    for c in choices:
        a = 'x' if abs(np.cos(float(c['yaw'])))>=abs(np.sin(float(c['yaw']))) else 'y'
        assert axis in ('all',a)
    wrist = select('wrist')
    solved = [w for w in wrist if w['status']=='solved']
    for w in solved:
        assert np.cos(float(w['stock_yaw'])-float(w['reverse_yaw'])) < -.99997
    if jaw=='reverse':
        assert len(solved)==sum(bool(c['pad_yaw']) for c in choices)
    sweeps = select('sweep')
    forecast = [x for x in sweeps if x['forecast']=='1']
    live = [x for x in sweeps if x['forecast']=='0']
    assert [x['status'] for x in forecast]==[x['status'] for x in aux['options'] if x['status']]
    for x in sweeps:
        if profile!='normal' and x['method']=='B' and x['pitch']:
            assert abs(float(x['pitch'])-spec['profiles'][profile][1])<=.005001
    selected = [c for c in choices if c['selected']=='1']
    if int(r['issued']):
        assert selected and int(r['n_T4'])>0
    targets = [x for x in forecast if x['pan_goal']]
    crossed = [x for x in targets if float(x['pan_goal'])*float(x['pan_start'])<=0]
    witnesses = [x for x in forecast if x.get('link')=='shoulder' and x['geom']=='9']
    for x in witnesses:
        assert float(x['shell_height_mm'])>=50 and x['round_shell']=='1'
        val = clearance(float(x['pan']),*map(float,(x['center_x'],x['center_y'],x['radius_mm'],x['pad_mm'])))
        assert abs(val-float(x['upper_mm']))<1e-8
    seed = int(r['seed'])
    group = 'blocked' if seed in spec['blocked'] else ('pilot' if r['original'].endswith('_pilot') else 'retained')
    if group=='blocked' and r['mode'] in spec['factorial']:
        # Signed pad direction in the actual lifted forecast, not just the requested grasp label.
        vector = np.array([[np.cos(float(x['pad_yaw'])),np.sin(float(x['pad_yaw']))] for x in forecast])
        direction = np.array([1,0] if axis=='x' else [0,1])*(1 if jaw=='stock' else -1)
        assert np.all(vector@direction>.999)
    record = dict(group=group,seed=seed,fixture=r['group'],original=r['original'],job=r['job'],mode=r['mode'],
                  choices=len(choices),wrist=len(wrist),flipped=len(solved),
                  T2=r['n_T2'],T4=r['n_T4'],forecast=len(forecast),pan_pairs=len(targets),
                  cross_zero=len(crossed),shoulder=len(witnesses),live=len(live),
                  live_B=sum(x['method']=='B' and x['planned']=='1' for x in live),
                  selected_axis=selected[0]['pad_yaw'] if selected else None,
                  **{k:r[k] for k in FIELDS})
    at = {e['state']:int(e['commands'])//20 for e in aux['stages']}
    home = at.get('RETURN_HOME')
    if home is not None and r['home_time']:
        required = round(float(r['home_time'])*30)
        record.update(home_start=home,required=required,remaining=900-home,slack=900-home-required)
        if r['failure']=='RETURN_HOME' and r['reason']=='horizon':
            assert required+home>=900
    if 'VERIFY_FREE_SPACE' in at:
        record.update(carry_start=at['TRANSPORT'],carry_frames=at['VERIFY_FREE_SPACE']-at['TRANSPORT'])
    if 'VERIFY_SUPPORT' in at:
        record.update(place_frames=at['VERIFY_SUPPORT']-at['PLACE'])
    for label,values in [('forecast',forecast),('live',live)]:
        for k in ('height_mm','pitch','pan_start','pan_goal','upper_mm'):
            vals = [float(x[k]) for x in values if x.get(k)]
            if vals:
                record[label+'_'+k+'_min'] = min(vals)
                record[label+'_'+k+'_max'] = max(vals)
    return record,forecast


def totals(data):
    keys = ['plan','hold','transfer','verified','seated60','home15','home','recovered','collision','unexpected','drop']
    return dict(n=len(data),**{k:sum(int(r[k]) for r in data) for k in keys},
                grasp=sum(int(r['issued'])>0 for r in data),
                reasons=dict(Counter(r['reason'] or r['stop'] for r in data)),
                veto=sum(bool(r['veto']) for r in data))


def summarize():
    spec,rows = load()
    paired,stress,events,retained,screen = [],[],{},[],[]
    for (seed,mode),(r,aux) in sorted(rows.items()):
        info,sweeps = evaluate(r,aux,spec)
        if info['group']=='retained':
            retained.append(info)
        if mode in spec['paired']:
            paired.append(info)
        if mode==spec['paired'][0]:
            # First measured forecast only. Missing geometry is unknown, never clear.
            first = sweeps[0] if sweeps else None
            gate = dict(group=info['group'],seed=seed,screen='unknown',forecast=len(sweeps),
                        witnesses=info['shoulder'],reason=r['reason'],recovered=r['recovered'])
            if first and first['round_shell']=='1' and float(first['shell_height_mm'])>=50:
                geom = {k:float(first[k]) for k in ('center_x','center_y','radius_mm','pad_mm')}
                result = bound(*geom.values())
                gate.update(**geom,**result,screen='blocked' if result['home_upper_mm']<0 else 'inconclusive')
            screen.append(gate)
        if seed not in spec['blocked']:
            continue
        if mode in spec['factorial']:
            stress.append(info)
        for x in sweeps:
            assert x['round_shell']=='1' and float(x['shell_height_mm'])>=50
            k = seed,*map(float,(x['center_x'],x['center_y'],x['radius_mm'],x['pad_mm']))
            if k not in events:
                events[k] = dict(seed=seed,center_x=k[1],center_y=k[2],radius_mm=k[3],pad_mm=k[4],
                                 **bound(*k[1:]),sweeps=0,ik=0,cross=0,witnesses=0)
            e = events[k]
            e['sweeps'] += 1
            e['ik'] += int(bool(x['pan_goal']))
            e['cross'] += int(bool(x['pan_goal']) and float(x['pan_start'])*float(x['pan_goal'])<=0)
            e['witnesses'] += int(x.get('link')=='shoulder' and x.get('geom')=='9')
    for seed in spec['blocked']:
        for axis in ('x','y'):
            for jaw in ('stock','reverse'):
                def predictions(profile):
                    aux = rows[seed,f'{axis}-{jaw}-{profile}'][1]
                    return [x for x in aux['sensing'] if x['kind']=='sweep' and x['forecast']=='1']
                normal = predictions('normal')
                for m in ('raised','high'):
                    compare = predictions(m)
                    assert len(normal)==len(compare)
                    for a,b in zip(normal,compare):
                        assert a['pad_yaw']==b['pad_yaw'] and a['pan_start']==b['pan_start']
                        assert abs(float(b['height_mm'])-float(a['height_mm'])-spec['profiles'][m][0])<1e-7
    assert len(stress)==24 and len(paired)==57
    assert len(retained)==30
    write(OUT/'preflight.csv',screen)
    write(OUT/'controls.csv',retained)
    write(OUT/'paired.csv',paired)
    write(OUT/'factorial.csv',stress)
    write(OUT/'shoulder.csv',events.values())
    scores = []
    for group in ('blocked','retained','pilot'):
        group_data = [r for r in paired if r['group']==group]
        good = lambda mode: {r['seed'] for r in group_data if r['mode']==mode and int(r['recovered'])}
        first = good(spec['paired'][0])
        for m in spec['paired']:
            scores.append(dict(group=group,mode=m,**totals([r for r in group_data if r['mode']==m]),
                               lost=sorted(first-good(m)),gained=sorted(good(m)-first)))
        union = set.union(*(good(m) for m in spec['paired']))
        scores.append(dict(group=group,mode='hindsight_union',n=len(group_data)//3,recovered=len(union)))
    all_rows = [r for r,_ in rows.values()]
    summary = dict(overall=totals(all_rows),
                   controls={m:totals([r for r in retained if r['mode']==m]) for m in (*spec['paired'],*CONTROL)},factorial=totals(stress),paired=scores,
                   ticks=sum(int(r['steps']) for r in all_rows),
                   frames_checked=sum(int(a['receipts'][0]['comparisons']) for _,a in rows.values()),
                   factorial_counts={k:sum(r[k] for r in stress) for k in
                       ('choices','wrist','flipped','forecast','pan_pairs','cross_zero','shoulder')},
                   peak={k:max(float(r[k]) for r in all_rows if r[k]) for k in
                       ('peak_pad_n','peak_load_n','rest_error','rest_speed','slip_mm')})
    save(OUT/'summary.json',summary)
    return summary


def interrupted(scratch):
    # V1 logs are diagnostic only. Rerun the identical seven pairs with the full pilot in V2.
    import base64
    import re
    records = []
    for job in ('postbase','postx','posty'):
        old = scratch/(job+'-v1')
        status = (old/'status').read_text()
        log = (scratch/(job+'1-live.log')).read_text()
        assert 'KernelWorkerStatus.ERROR' in status and 'ValueError: bad split or duplicate episode' in log
        book = next(old.glob('*.ipynb'))
        payload = base64.b64decode(re.search(r"b64decode\('([^']+)'\)",book.read_text())[1])
        for line in sorted(set(re.findall(r'^POST [^\n]+',log,re.M))):
            _,mode,track,stop = line.split()
            records.append(dict(job=job,version=1,bundle=sha256(payload).hexdigest(),mode=mode,
                                original=track,stop=stop,run='ERROR',included=0,
                                error='unique_split rejected posture_pilot before pilot episode'))
    return records


if __name__=='__main__':
    if len(sys.argv)>1:
        write(OUT/'interrupted.csv',interrupted(Path(sys.argv[1])))
        with patch.object(previous,'OUT',OUT):
            save(OUT/'runs.json',[previous.import_run(Path(sys.argv[1]),job,v) for job,v in JOBS.items()])
    print(json.dumps(summarize(),indent=2))
