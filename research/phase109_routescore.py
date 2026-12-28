"""Aggregate all checked knots, all strict physical endpoints and per-scene paired decisions."""
from collections import Counter
from pathlib import Path
import json
from statistics import mean,median
from phase109_collect import digest
from phase109_routebank import OUT,PRIVATE,schedule,read,write,save
from phase109_routeselect import BUDGETS,pools,winner,required

DEVELOPMENT=[x for x in schedule() if x['split']=='development']


def verify_bank():
    assert list(schedule())==json.loads((OUT/'scenes.json').read_bytes())
    cfg=json.loads((OUT/'fit.json').read_bytes())
    assert cfg['teachers']==digest(OUT/'teachers.csv')
    assert cfg['source']==digest(Path(__file__).with_name('phase109_routefit.py'))
    assert len(cfg['models'])==9 and cfg['seed_for_execution']==109
    assert {(r['model'],r['seed']) for r in cfg['models']}=={
        (m,k) for m in ('mse','directional','diffusion') for k in (109,209,309)}
    data=read(OUT/'teachers.csv')
    assert len(data)==678
    expected={x['case']:x for x in schedule() if x['split']!='development'}
    assert Counter(r['case'] for r in data)=={k:6 for k in expected}
    for x in data:
        case=expected[x['case']]
        assert int(x['parent'])==case['parent'] and x['split']==case['split'] and int(x['seed'])==case['seed']
        assert int(x['valid'])==int(x['reason']=='pass')
        if x['valid']=='1':
            assert int(x['n600'])>0 and float(x['servo_mm'])>0 and float(x['residual_mm'])>0
    for part in ('train','validation'):
        assert cfg[part]==sum(int(v['valid']) for v in data if v['split']==part)
    return data


def inputs():
    for scene in DEVELOPMENT:
        for prefix,n in [('classic',6),('learned',39)]:
            rows=read(PRIVATE/(prefix+'-'+scene['case']+'.csv'))
            assert len(rows)==n,(scene['case'],prefix,len(rows))
            for x in rows:
                yield x


def inspect(scene,rows):
    assert len(rows)==len({r['name'] for r in rows})==45
    assert len({r['start'] for r in rows})==1
    kinds=dict(mse=1,directional=3,kmeans=3,diffusion=32)
    assert Counter(r['model'] for r in rows)==dict(kinds,direct=1,left=1,right=1,above=1,mean=1,rrt=1)
    for method,n in kinds.items():
        assert [int(r['rank']) for r in rows if r['model']==method]==list(range(n))
    assert required([r for r in rows if r['model'] in kinds])=={
        r['name'] for r in rows if r['model'] in kinds and r['selected']=='1'}
    observed={}
    for r in rows:
        assert int(r['parent'])==scene['parent'] and int(r['seed'])==scene['seed']
        if r['valid']!='1':
            assert not int(r['executed']) and not r['command'] and not r['strict']
            continue
        assert r['reason']=='pass' and float(r['residual_mm'])>0 and float(r['servo_mm'])>0
        assert int(r['n600'])==round(float(r['seconds'])*600)
        if r['unrun']:
            assert not r['strict'] and r['unrun']=='not_selected_ceiling_known' and not int(r['executed'])
            assert not int(r['selected']) and any(s['model']==r['model'] and s['strict']=='1' and
                    int(s['rank'])<int(r['rank']) for s in rows)
            continue
        if r['duplicate']:
            original=observed[r['command']]
            assert original['name']==r['duplicate'] and not int(r['executed'])
            assert all(original[k]==r[k] for k in ('stop','steps','arrived','seated60','home15','complete','strict'))
        else:
            assert r['command'] not in observed and int(r['executed'])
            observed[r['command']]=r
        assert int(r['steps'])<=18000
        if r['fresh']=='1':
            assert all(r[k]=='clear' and float(r[k+'_mm'])<=4.5 for k in ('precheck','roi_guard'))
        if r['strict']=='1':
            assert all(int(r[k]) for k in ('arrived','fresh','lower','home','complete','seated60','home15'))
            assert all(not int(r[k]) for k in ('collision','unexpected','drop'))
            assert float(r['peak_n'])<=12


def choices(rows):
    for scene in DEVELOPMENT:
        batch=[r for r in rows if r['case']==scene['case']]
        inspect(scene,batch)
        for mode,budget,group,spent in pools(batch):
            choice=winner(group)
            chosen=next((r for r in group if r['name']==choice),None)
            if chosen:
                assert chosen['strict'] and not chosen['unrun']
            valid=sum(int(r['valid']) for r in group)
            ceiling=int(any(r['strict']=='1' for r in group))
            if not ceiling:
                assert not any(r['unrun'] for r in group)
            row=dict(case=scene['case'],model=mode,budget=budget,n=len(group),
                valid=valid,plan=int(bool(choice)),name=choice,ms=spent,oracle=ceiling,
                stop=chosen['stop'] if chosen else 'no_approved_path',
                route=chosen['kind'] if chosen else '',kinds=len(set(r['kind'] for r in group if r['valid']=='1')))
            for key in ('arrived','seated60','home15','complete','strict'):
                row[key]=int(chosen[key]) if chosen else 0
            assert row['strict']<=ceiling<=row['plan']
            yield row


def metrics(rows):
    pairs={(r['case'],r['model'],r['budget']):r for r in rows}
    assert len(pairs)==len(rows)
    for mode,budget in dict.fromkeys((r['model'],r['budget']) for r in rows):
        group=[r for r in rows if r['model']==mode and r['budget']==budget]
        assert len(group)==len(DEVELOPMENT)
        out=dict(model=mode,budget=budget,scenes=len(group))
        for key in ('n','valid','plan','arrived','seated60','home15','complete','strict','oracle'):
            out[key]=sum(r[key] for r in group)
        for key in ('direct','rules','mse'):
            changes=[r['strict']-pairs[r['case'],key,'full']['strict'] for r in group]
            out[key+'_won']=changes.count(1)
            out[key+'_lost']=changes.count(-1)
        yield dict(out,diverse=sum(r['kinds']>1 for r in group),mean_ms=mean(r['ms'] for r in group),
                   median_ms=median(r['ms'] for r in group))


def validation():
    data=read(OUT/'validation.csv')
    cases=Counter(r['case'] for r in read(OUT/'teachers.csv') if r['valid']=='1' and r['split']=='validation')
    sizes=dict(mse=1,directional=3,kmeans=3,diffusion=32)
    keys={(c,m,seed,k) for c in cases for m in sizes for k in BUDGETS
          for seed in ((803,) if m=='kmeans' else (109,209,309))}
    assert len(data)==len(keys)==13*10*len(BUDGETS)
    for row in data:
        c,m,v,k=row['case'],row['model'],int(row['seed']),int(row['k'])
        keys.remove((c,m,v,k))
        assert int(row['n'])==min(sizes[m],k) and int(row['labels'])==cases[c]
        assert 0<=float(row['closest_rad'])<=float(row['average_rad'])+1e-12
    for mode,k in dict.fromkeys((x['model'],x['k']) for x in data):
        part=[x for x in data if x['model']==mode and x['k']==k]
        scores=[mean(float(x['closest_rad']) for x in part if x['seed']==s)
                for s in sorted({x['seed'] for x in part})]
        yield dict(model=mode,k=int(k),unique=int(part[0]['n']),mean_rad=mean(scores),
                   min_rad=min(scores),max_rad=max(scores),avg_pair_rad=mean(float(x['average_rad']) for x in part))


def summary(rows,selections):
    executed=[r for r in rows if r['executed']=='1']
    held=Counter(r['stop'] for r in executed)
    upper=[s['case'] for s in DEVELOPMENT if any(r['case']==s['case'] and r['oracle'] for r in selections)]
    return dict(scenes=len(DEVELOPMENT),slots=len(rows),valid=sum(int(r['valid']) for r in rows),
                unique_runs=len(executed),duplicate=sum(bool(r['duplicate']) for r in rows),
                not_selected=sum(bool(r['unrun']) for r in rows),stops=held,successful_cases=upper,
                incidents={k:sum(int(r[k]) for r in executed) for k in ('collision','unexpected','drop')},
                veto=Counter(r['reason'] for r in rows if r['valid']=='0'))


if __name__=='__main__':
    verify_bank()
    write(OUT/'candidates.csv',list(inputs()))
    rows=read(OUT/'candidates.csv')
    selected=list(choices(rows))
    write(OUT/'decisions.csv',selected)
    write(OUT/'metrics.csv',list(metrics(selected)))
    write(OUT/'rmse.csv',list(validation()))
    save(OUT/'summary.json',summary(rows,selected))
