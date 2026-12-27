"""Reconcile the pre-grasp boundaries, independent depth geometry, and full single-block tasks."""
from collections import Counter
from hashlib import sha256
import json
from unittest.mock import patch
import numpy as np

from phase109_book import bundle,digest,source_path,CROSS_FAILED
from phase109_crossalloc import OUT,SPAN,prior,design
from phase109_crossaudit import singles,VIEWS
from phase109_crosspairs import design as double_design
from phase109_crosssplit import COHORTS,split
from phase109_recovery_score import read,write,save
from phase109_prescore import terminal,events
from phase109_glimpsescore import scores
import phase109_spanscore as span
import phase109_twinscore as twin

BASE = {k:v for k,v in COHORTS.items()} | {'sidenew':['crossbase']}
FILES = {job:OUT/(job+'.json') for job in COHORTS} | dict(sidehide=SPAN/'hidden.json',sidemore=OUT/'more.json')


def rejected():
    """Verify excluded builds separately, keeping their original source and raw stop reasons."""
    for job in CROSS_FAILED:
        root = OUT/job
        meta = json.loads((root/'run.json').read_bytes())
        setup = json.loads((root/'setup.json').read_bytes())
        assert meta['status']=='COMPLETE' and meta['private'] and meta['version']==1
        assert meta['id']=='geekdele/so101-phase109-'+job and not meta['internet'] and meta['device']=='CPU'
        assert meta['bundle']==sha256(bundle(job)).hexdigest()
        assert all(digest(root/name)==h for name,h in meta['metrics'].items())
        assert all(digest(source_path(job,name))==h for name,h in setup['source'].items())
        assert digest(root/'mounts.json')==digest(SPAN/'spanprobe/mounts.json')
        if job in ('crosshide','crossmore'):
            data = read(root/'boundary.csv')
            cross = [x for x in data if x['controller']=='Cross']
            assert all(not int(x['cross_views'] or 0) for x in cross)
            field = 'cross_status'
            audit = cross
        else:
            data = cross = read(root/'trials.csv')
            audit = [x for x in read(root/'sensing.csv') if x['kind']=='cross']
            assert not any(int(x['views']) for x in audit)
            field = 'status'
        assert not any(int(x['steps']) for x in cross)
        yield dict(job=job,records=len(data),affected_arm=len(cross),views=0,
                   locked=sum(x[field]=='front_obstruction' for x in audit),excluded='angle_name_collision')


def registry():
    cfg = json.loads((OUT/'fixtures.json').read_bytes())
    with design():
        assert cfg['positive']==prior.verify(cfg['random'],read(OUT/'screen.csv'))
    for key,items in split():
        assert items==json.loads(FILES[key].read_bytes())
    reverse = {v:k for k,refs in BASE.items() for v in refs}
    groups = {s:(reverse[job],label,scene) for s,(job,label,scene) in span.registry().items()}
    for label,items in cfg.items():
        for item in items:
            groups[str(item['seed'])]=('sidenew',label,item['scene'])
    assert len(groups)==len(set(x[2] for x in groups.values()))==128
    assert singles()==json.loads((OUT/'control.json').read_bytes())
    return groups


def validated(job):
    with patch.multiple(twin,OUT=OUT,FILES=FILES):
        if job in (*BASE,'crossbase'):
            return twin.load(job)
        twin.checks(job)
    return boundaries(job)


def boundaries(job):
    rows = read(OUT/job/'boundary.csv')
    indexed = {(x['id'],x['controller']):x for x in rows}
    assert len(rows)==len(indexed)
    for r in rows:
        assert not r['latched'] and r['state'] in ('OBSERVE','SELECT_TARGET','ESTIMATE_POSE')
        assert int(r['plan'])==int(r['reason']=='planning_boundary')
        if int(r['steps']):
            assert float(r['min_mm'])>8 and int(r['look'])>0
    return indexed


def agreement(obs,facts):
    n = int(obs.get('views') or 0)
    row = dict(views=n,identical=0)
    if not n:
        return row
    assert n in (1,2) and int(obs['blocked'])==int(facts['blocked'])>0
    assert int(obs['original_cells'])==int(facts['base_cells'])
    for angle,key in [(270,'a270'),(90,'both')][:n]:
        assert obs[f'cells_{angle}']==facts[key+'_cells']
        assert len(obs[f'digest_{angle}'])==64 and obs[f'digest_{angle}']==facts[f'digest_{angle}']
        row['identical'] += int(obs[f'digest_{angle}']==facts[f'digest_{angle}'])
    key = 'both' if n==2 else 'a270'
    assert obs['status']==facts[key+'_status']
    assert abs(float(obs['upper_mm'])-float(facts[key+'_upper_mm']))<1e-6
    assert (n==2)==(facts['a270_status']=='unseen_space')
    assert (float(obs['upper_mm'])<28)==(obs['status']=='continue_checks')
    return dict(row,upper_mm=obs['upper_mm'],cells=obs['cells'],wall_ms=obs['wall_ms'])


def negative(job,cohort):
    items = json.loads(FILES[job].read_bytes())
    arms = validated(job)
    facts = {x['id']:x for x in read(OUT/(cohort+'.csv'))}
    assert len(arms)==3*len(items)==3*len(facts)
    if cohort=='previous':
        old = {x['id']:x for x in read(SPAN/'occluded.csv')}
    else:
        assert items==[x for x in double_design() if not x['excluded']]
    for i,item in enumerate(items):
        k = item['id']
        f = facts[k]
        row = dict(id=k,seed=f['seed'],cohort=cohort,width=item['width'],background=item['background'],
                   hidden_original=int(f['top_original']==f['front_original']=='0'),
                   hidden_added=int(f['top_added']==f['front_added']=='0'))
        for j,name in enumerate(('Span','Lock','Cross')):
            a = arms[k,name]
            assert int(a['seed'])==item['seed'] and int(a['order'])==(j-i)%3
            if a['diameter_mm']:
                assert abs(float(a['diameter_mm'])-float(f['diameter_mm']))<1e-6
            row.update({name:int(a['plan']),name+'_stop':a['reason'],name+'_steps':int(a['steps']),
                        name+'_prepare_ms':float(a['prepare_ms']),name+'_packets':int(a['packets'])})
            if a['plan']=='1':
                row[name+'_original_mm'] = float(a['block_mm'])
                row[name+'_added_mm'] = float(a['second_mm'])
            if name=='Cross':
                row.update(agreement({k[6:]:v for k,v in a.items() if k.startswith('cross_')},f))
                if row['views']:
                    assert a['reason']=='unseen_space'
        if cohort=='previous':
            assert all(str(row[q])==old[k][q] for q in ('Span','Span_stop','Span_steps'))
        yield row


def static():
    data = read(OUT/'single.csv')
    shadows = {x['seed']:x for x in read(OUT/'shadow.csv')}
    assert len(data)==128 and set(shadows)=={r['seed'] for r in data if r['gate']=='continue_checks'}
    assert len(set(r['seed'] for r in data))==128
    low = {x['seed']:x for x in read(OUT/'low.csv')}
    for group,subset in [('previous',data[:104]),('new',data[104:]),('all',data),
                        ('pilot_low',list(low.values())),('pilot_high',[x for x in data if x['seed'] in low])]:
        eligible = [x for x in subset if x['gate']=='continue_checks' and shadows[x['seed']]['gate_sigma']=='1']
        for key in ['base',*['a'+str(a) for a in VIEWS],'both']:
            row = dict(group=group,view=key,n=len(subset),eligible=len(eligible),
                       continued=sum(x[key+'_status']=='continue_checks' for x in eligible),
                       median_cells=np.median([int(x[key+'_cells']) for x in eligible]))
            if key in ('a180','a90','a270') and group!='pilot_low':
                row.update(hide_robot=sum(shadows[x['seed']][key+'_status']=='continue_checks' for x in eligible))
            yield row


def negatives():
    return list(negative('sidehide','previous'))+list(negative('sidemore','more'))


def single(job,groups,control):
    original = {}
    for source in BASE[job]:
        baseline = validated(source) if source=='crossbase' else span.validated(source)
        assert original.keys().isdisjoint(baseline)
        original.update({s:(source,a) for s,a in baseline.items()})
    data = validated(job)
    assert data.keys()==original.keys()=={s for s,g in groups.items() if g[0]==job}
    facts = {x['seed']:x for x in read(OUT/'single.csv')}
    shadow = {x['seed']:x for x in read(OUT/'shadow.csv')}
    for s in sorted(data):
        source,(old,_,_) = original[s]
        new,trace,frames = data[s]
        assert old['initial']==new['initial'] and old['scene']==new['scene']==groups[s][2]
        assert old['mode']==new['mode'] and old['split']==new['split']=='diagnostic'
        m = scores(new)
        rec = dict(seed=s,job=job,group=groups[s][1],source=source,same=int(old['sha256']==new['sha256']),
                   clean_stop=terminal(old),stop=terminal(new),frames=frames,sim_s=new['sim_s'],**m)
        rec.update({'clean_'+k:v for k,v in scores(old).items()})
        checks = events(trace,'cross')
        assert len(checks)<=1
        e = checks[0] if checks else {}
        if e:
            assert e['tick']=='0' and e['phase']=='OBSERVE' and int(e['blocked'])==958
        rec.update(check=e.get('status',new['reason']),**agreement(e,facts[s]))
        # The decision is the one actually executed. A fused, single-view centre can
        # differ from its input by one floating-point rounding step on another platform.
        first = events(trace,'first')
        if facts[s]['gate']=='continue_checks':
            observation, = first
            assert observation['status']=='continue_checks'
            run_sigma = float(observation['sigma_mm'])
            local_sigma = float(shadow[s]['sigma_mm'])
            assert abs(run_sigma-local_sigma)<1e-9
            rec.update(run_sigma_mm=run_sigma,local_sigma_mm=local_sigma,
                       sigma_changed=int((run_sigma>4)!=(local_sigma>4)))
            if run_sigma>4:
                assert not e and rec['stop']=='blocked_without_bin'
                rec['gate'] = 'sigma_limit'
            else:
                assert rec['views'] and rec['check']=='continue_checks'
                rec['gate'] = 'continue_checks'
        else:
            rec['gate'] = facts[s]['gate']
            assert rec['stop']=={'unknown':'blocked_without_bin','placement_infeasible':'placement_infeasible'}[rec['gate']]
        if not rec['views']:
            assert rec['gate']!='continue_checks' and not rec['selected'] and not rec['steps']
        if control:
            a,lock,clean = (control[s,x] for x in ('Span','Lock','Cross'))
            assert lock['width']==a['width']=='30' and clean['width']=='0'
            assert lock['plan']==lock['steps']=='0'
            for r,ref in [(clean,old),(a,new)]:
                if r is clean or rec['views']:
                    assert int(r['plan'])==int('PLAN_GRASP' in ref['states'].split('|'))
            assert a['seed']==s==lock['seed']==clean['seed']
            rec.update(plate_plan=int(a['plan']),plate_stop=a['reason'],plate_steps=int(a['steps']),
                       lock_stop=lock['reason'],lock_plan=int(lock['plan']),
                       clear_plan=int(clean['plan']),cross_plan=int('PLAN_GRASP' in new['states'].split('|')))
        yield rec


def tasks(rows):
    new = [x for x in rows if x['job']=='sidenew']
    for name,part in [('previous',[x for x in rows if x['job']!='sidenew']),('new',new),
                      ('random',[x for x in new if x['group']=='random']),
                      ('positive',[x for x in new if x['group']=='positive']),('all',rows)]:
        row = dict(group=name,n=len(part))
        for key in ('clear_plan','plate_plan','cross_plan','lock_plan','same','selected','plan','hold','transfer',
                    'fresh','lower','opened','arrival_home','recovered','clean_selected','clean_plan',
                    'clean_hold','clean_arrival_home','clean_recovered','views','identical'):
            row[key] = sum(x[key] for x in part)
        row.update(lost=sum(x['clean_recovered']>x['recovered'] for x in part),
                   gained=sum(x['clean_recovered']<x['recovered'] for x in part),
                   checked=sum(x['views']>0 for x in part),second=sum(x['views']==2 for x in part),
                   clean_moved=sum(x['clean_steps']>0 for x in part),moved=sum(x['steps']>0 for x in part),
                   plate_veto=sum(x['plate_plan']>x['cross_plan'] for x in part),
                   plate_gain=sum(x['plate_plan']<x['cross_plan'] for x in part))
        yield row


def changes(rows):
    for x in rows:
        if x['recovered']==x['clean_recovered'] and x['cross_plan']==x['plate_plan']:
            continue
        yield {k:x[k] for k in ('seed','source','job','clean_recovered','clean_stop','plate_stop',
                                 'plate_plan','plate_steps','cross_plan','gate','check','views','stop','steps','recovered')}


def latency(rows,negative):
    # Measure the veto only. It includes ray checks, rendering and the private sensor receipt.
    for group in ('previous','more'):
        selected = [r for r in negative if r['cohort']==group and r['views']]
        yield timing(group,selected)
        all_rows = [r for r in negative if r['cohort']==group]
        for name in ('Span','Lock','Cross'):
            times = [r[name+'_prepare_ms'] for r in all_rows]
            yield dict(group=group,stage='prepare',controller=name,n=len(times),
                       median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                       shortest_ms=min(times),longest_ms=max(times))
    for group,n in [('single_first',1),('single_second',2)]:
        yield timing(group,[r for r in rows if r['views']==n])


def timing(group,data):
    times = [float(r['wall_ms']) for r in data]
    return dict(group=group,stage='side_check',controller='Cross',n=len(data),images=sum(r['views'] for r in data),
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                shortest_ms=min(times),longest_ms=max(times))


def report(rows,negative):
    data = [x for job in (*BASE,'crossbase') for x in read(OUT/job/'trials.csv')]
    captures = [x for job in (*BASE,'crossbase') for x in read(OUT/job/'receipts.csv')]
    assert len(data)==len(captures)==152
    return dict(rollouts=len(data),samples=sum(int(x['steps']) for x in data),
            exact=sum(int(x['exact']) for x in captures),
            incidents={k:sum(int(r[k] or 0) for r in data) for k in ('collision','unexpected','wrong','drop')},
            stops=Counter(x['stop'] for x in rows),
            gates=Counter(x['gate'] for x in rows),
            sigma_changed=[x['seed'] for x in rows if x.get('sigma_changed')],
            clean_stops=Counter(x['clean_stop'] for x in rows),
            plate_vetoes=[x['seed'] for x in rows if x['plate_plan']>x['cross_plan']],
            losses={x['seed']:x['stop'] for x in rows if x['clean_recovered']>x['recovered']},
            gains=[x['seed'] for x in rows if x['clean_recovered']<x['recovered']],
            view_ms=np.percentile([float(x['wall_ms']) for x in rows if x['views']],[50,95]).tolist(),
            cameras=sum(x['views'] for x in negative+rows),identical=sum(x['identical'] for x in negative+rows),
            negative=[dict(subset=k,n=len(ss),**{p:sum(x[p] for x in ss) for p in ('Span','Cross','Lock','views')},
                           stops=Counter(x['Cross_stop'] for x in ss))
                     for k in ('previous','more') for ss in [[x for x in negative if x['cohort']==k]]])


def compare():
    groups = registry()
    control = {}
    for job,batch in split():
        rows = boundaries(job)
        assert len(rows)==3*len(batch['controls'])
        for i,item in enumerate(batch['controls']):
            for j,arm in enumerate(('Span','Lock','Cross')):
                key = item['id'],arm
                assert key not in control and int(rows[key]['order'])==(j-i)%3
                control[key] = rows[key]
    assert len(control)==384
    return [r for job in BASE for r in single(job,groups,control)]


if __name__=='__main__':
    write(OUT/'excluded.csv',list(rejected()))
    write(OUT/'views.csv',list(static()))
    neg = negatives()
    write(OUT/'negative.csv',neg)
    data = compare()
    write(OUT/'paired.csv',data)
    write(OUT/'tasks.csv',list(tasks(data)))
    write(OUT/'changes.csv',list(changes(data)))
    write(OUT/'latency.csv',list(latency(data,neg)))
    save(OUT/'summary.json',report(data,neg))
