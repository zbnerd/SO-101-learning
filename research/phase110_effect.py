"""No new trials. Decompose scoring, actual camera changes, command changes and outcomes."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

from phase09_expert_pack import unpack
from phase110_layouts import OUT,ROOT,digest,read,write
from phase110_roll import ARMS


def effect(trials,events):
    rows = []
    groups = defaultdict(list)
    for r in events:
        groups[int(r['seed']),r['method']].append(r)
    for r in trials:
        actions = groups[int(r['seed']),r['method']]
        first = next((a for a in actions if a['kind']=='first'),{})
        camera = next((a for a in actions if a['kind']=='view_pick'),{})
        scores = [a for a in actions if a['kind']=='view_score']
        raw = [a for a in actions if a['kind']=='bin'][:3]
        claimed = [a for a in actions if a.get('action')=='arm_choice']
        seen = [a for a in actions if a['kind']=='evidence']
        last = next((a for a in actions if a['kind']=='target'),{})
        if scores:
            no_net = max(scores,key=lambda a:int(a['pixels']))['camera']
            top = next(a for a in scores if a['camera']=='top')
            best = next(a for a in scores if a['camera']==camera['camera'])
        else:
            top,best,no_net = {},{},''
        rows.append(dict(seed=r['seed'],method=r['method'],shape=r['shape'],reason=r['reason'],
                         initial_views='|'.join(a.get('status','') for a in raw),
                         observed_shapes='|'.join(a.get('name','') for a in raw),
                         shoulder=first.get('status',''),scored=r['scored'],camera=r['camera'],
                         count_winner=no_net,agreement_changed=int(bool(scores) and no_net!=r['camera']),
                         top_pixels=top.get('pixels',''),chosen_pixels=best.get('pixels',''),
                         initial_block=seen[0].get('cube','') if seen else '',
                         look_rad=claimed[0]['angle'] if claimed else '',
                         max_orphans=max((int(v['orphan']) for v in seen),default=0),
                         target=last.get('status',''),steps=r['steps'],outcome=r['recovered']))
    return rows


def compare(paired):
    result=[]
    for shape in ('all','round_bin','square_bin'):
        cases=[r for r in paired if shape=='all' or r['shape']==shape]
        for first,second in [('base','geometry'),('base','learned'),('geometry','learned')]:
            k=first+'_'+second
            diff=Counter(int(r[k+'_delta']) for r in cases)
            result.append(dict(group=shape,pair=k,n=len(cases),gains=diff[1],losses=diff[-1],
                delta_pp=100*(diff[1]-diff[-1])/len(cases),
                camera_switches=sum(r[first+'_camera']!=r[second+'_camera'] and
                                    (int(r[first+'_changed']) or int(r[second+'_changed'])) for r in cases),
                different_commands=sum(int(r[k+'_same_ctrl'])==0 for r in cases),
                different_joints=sum(int(r[k+'_same_q'])==0 for r in cases),
                same_result=sum(r[first+'_reason']==r[second+'_reason'] for r in cases)))
    return result


def pilot(path):
    previous, = [r for r in read(ROOT/'results/phase10-shade-v1/paired.csv') if r['seed']=='6251006']
    result = []
    base = 'pilot0' if (path/'pilot0').exists() else 'pilot/0/base'
    for arm,where in [('base',base),('learned','pilot/0/learned')]:
        dst=path/where/'all-stock-normal/blocks/recovery109-6251006-both'
        entry=dict(unpack(dst))
        logs=[json.loads(v)['data'] for v in entry['labels.jsonl'].splitlines()]
        row,=[x['result'] for x in logs if 'result' in x]
        assert row['scene']==previous['scene'] and row['initial']==previous['initial']
        if arm=='base':
            assert row['recovered']==int(previous['new_recovered']) and row['steps']==int(previous['new_steps'])
        result.append(dict(seed=6251006,method=arm,initial=row['initial'],reason=row['reason']
                           if row['stop']!='COMPLETE' else 'COMPLETE',steps=row['steps'],recovered=row['recovered'],
                           payload=digest(dst/'payload.zst')))
    return result


def squares(trials,events):
    """Reconstruct the first three-frame selection from the event log, before any retry."""
    for row in trials:
        if row['method']!='base' or row['shape']!='square_bin':
            continue
        subset=[x for x in events if x['seed']==row['seed'] and x['method']=='base']
        target=next((i for i,x in enumerate(subset) if x['kind']=='target'),None)
        evidence={}
        if target is not None:
            j=max(i for i,x in enumerate(subset[:target]) if x['kind']=='frame')
            f=subset[j]
            objs=[x for x in subset[j+1:target] if x['kind']=='object']
            assert int(f['frame'])==2 and int(f['item_count'])==len(objs)
            evidence=dict(target=subset[target]['status'],orphan=f['orphan'],
                          objects='|'.join(v['name']+'='+v['status'] for v in objs),
                          high_bin_px=sum(int(v['high_px']) for v in objs if v['name']=='square_bin'),
                          high_block_px=sum(int(v['high_px']) for v in objs if v['name']=='block'))
            assert (bool(int(f['orphan'])) or any(v['status']!='visible' for v in objs))==(evidence['target']=='scene')
        yield dict(seed=row['seed'],failure=row['failure'],reason=row['reason'],**evidence)


def report(path):
    trials=read(OUT/'trials.csv')
    decisions=effect(trials,read(OUT/'sensing.csv'))
    write(OUT/'effect.csv',decisions)
    write(OUT/'square.csv',list(squares(trials,read(OUT/'sensing.csv'))))
    write(OUT/'changes.csv',compare(read(OUT/'paired.csv')))
    if (path/'pilot0').exists() or (path/'pilot/0/base').exists():
        write(OUT/'pilot.csv',pilot(path))
    rows=[]
    for arm in ARMS:
        for label in ('round_bin','square_bin'):
            group=[v for v in trials if v['method']==arm and v['shape']==label]
            by=Counter((r['failure'],r['reason'],r['moved']) for r in group)
            for (stage,code,moved),n in sorted(by.items()):
                rows.append(dict(method=arm,shape=label,failure=stage,reason=code,moved=moved,n=n))
    write(OUT/'stops.csv',rows)


if __name__=='__main__':
    report(Path(sys.argv[1]).resolve())
