"""Audit compressed blocks before deriving action outcomes. Never label a missing action."""
from pathlib import Path
import json, sys
import numpy as np
from phase110_explore import OUT, read, write, digest, FIELDS, lock, SETS
from phase110_outcomes import block, floor_checks, INCIDENTS


def fixture(split):
    data=[r for r in read(OUT/f'{split}_draws.csv') if int(r['accepted'])]
    assert len(data)==len(set(r['initial'] for r in data))==SETS[split][1]
    return data


def audit(root, f, arm):
    dst=root/f['split']/'trials'/f['seed']/arm
    marker=json.loads((dst/'done.json').read_text())
    assert marker['seed']==int(f['seed']) and marker['arm']==arm
    assert marker['lock']==digest(OUT/('pilot_protocol.json' if f['split']=='pilot' else 'lock.json'))
    for k,h in marker['source'].items():
        assert digest(dst/(k+'.csv'))==h
    trial,=read(dst/'trials.csv')
    receipt,=read(dst/'receipts.csv')
    trace,=read(dst/'audit.csv')
    assert all(trial[k]==f[k] for k in ('seed','initial','scene','shape'))
    assert int(trace['samples'])==int(trial['steps']) and trace['robot_bin_contacts']==trial['robot_wall']
    assert trial['states'].split('|')==[v['state'] for v in read(dst/'stages.csv')]
    n=block(dst,trial,receipt)
    events=read(dst/'sensing.csv')
    safety=floor_checks(trial,events)
    assert not any(int(trial[k] or 0) for k in (*INCIDENTS,'robot_wall'))
    ok=int(all(int(trial[k]) for k in ('hold','strict_complete','seated60','verified','home15','home')))
    assert ok==int(trial['recovered'])
    if ok:
        assert safety and trial['stop']=='COMPLETE'
    options=[v for v in events if v['kind']=='action_choice']
    gen=[v for v in events if v['kind']=='generated_path']
    assert len(options) in (0,2) and len(gen)==int(arm=='generated')
    record=dict(split=f['split'],seed=f['seed'],shape=f['shape'],scene=f['scene'],initial=f['initial'],method=arm,
                paired=int(bool(options)),winner='',angle='',cost_ms='',label='',**safety)
    keys=('steps','frames','selected','plan','hold','transfer','fresh','verified','seated60','home15',
          'strict_complete','recovered','robot_wall','ctrl_sha','q_sha','wall_s','sim_s',*INCIDENTS)
    record.update({k:trial[k] for k in keys})
    record.update(end=trial['stop'],failure=trial['failure'],reason=trial['reason'] if not ok else 'COMPLETE',
                  total_s=marker['seconds'],packets=n,exact=receipt['exact'],comparisons=receipt['comparisons'],
                  payload=receipt['payload'],manifest=receipt['manifest'],index=receipt['index'])
    if options:
        picked,=[v for v in options if int(v['picked'])]
        assert all(e['phase']=='OBSERVE' and e['tick']=='0' for e in options)
        assert all(any(e['kind']=='decision' and e['action']=='arm_view' and
            e['status']=='clear' and e['angle']==v['angle'] for e in events) for v in options)
        if arm in ('rule','alternate'):
            assert int(picked['candidate'])==int(arm=='alternate')
        assert trial['reason']!='screen_only'
        record.update(winner=picked['candidate'],angle=picked['angle'],label=ok,cost_ms=picked['wall_ms'])
        if gen:
            record.update(angle=gen[0]['angle'],blend=gen[0]['blend'],distinct=gen[0]['distinct'],
                          path_sha=gen[0]['path_sha'],path_frames=gen[0]['path_frames'])
    if f['split']=='test':
        assert trial['reason']!='screen_only'
    return record,options


def check_pair(left, right):
    assert len(left)==len(right)==2
    for i,(a,b) in enumerate(zip(left,right)):
        assert a['candidate']==b['candidate']==str(i)
        assert all(a[k]==b[k] for k in (*FIELDS,'angle','rule_score'))


def collect(root,split):
    logs,choices=[],[]
    for f in fixture(split):
        a,opts=audit(root,f,'rule')
        logs.append(a)
        if not opts:
            continue
        b,second=audit(root,f,'alternate')
        check_pair(opts,second)
        logs.append(b)
        for i,r in enumerate([a,b]):
            choices.append(dict(split=split,seed=f['seed'],candidate=i,angle=opts[i]['angle'],
                 score=opts[i]['rule_score'],**{k:opts[i][k] for k in FIELDS},hold=r['hold'],
                 label=r['label'],steps=r['steps'],reason=r['reason']))
    write(OUT/f'{split}_rollouts.csv',logs)
    write(OUT/f'{split}_choices.csv',choices)
    print(split,'scenes',len(fixture(split)),'paired',len(choices)//2,'success',sum(x['label'] for x in choices))


if __name__=='__main__':
    assert json.loads((OUT/'lock.json').read_text())==json.loads(json.dumps(lock()))
    for split in sys.argv[2:]:
        collect(Path(sys.argv[1]),split)
