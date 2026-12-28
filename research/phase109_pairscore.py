"""Paired development audit. Replays no policies and never exposes scores to the agents."""
from collections import Counter,defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
import base64
import io
import json
import re
import shutil
import sys
from zipfile import ZipFile

from phase109_book import bundle,SOURCES
from phase109_pairset import OUT,ROOT,JOBS,cohort,reference,read,digest
from phase109_recovery_score import write,save
from phase109_firstgate import evaluate
from phase109_spanreject import proof

POLICIES=('original','current','oracle')
MEASURES=('selected','plan','hold','transfer','fresh','lower','opened','verified','seated60',
          'home15','home','complete','strict_complete','recovered')
INCIDENTS=('collision','unexpected','drop','wrong','recontact')
BASIC=('setup.json','mounts.json','trials.csv','stages.csv','receipts.csv')


def collect(scratch,job):
    assert job in JOBS
    src=scratch/(job+'-v1')
    sent=scratch/job
    pull=scratch/('pull-'+job)
    info=json.loads((sent/'kernel-metadata.json').read_bytes())
    actual=json.loads((pull/'kernel-metadata.json').read_bytes())
    assert info['id']=='geekdele/so101-phase109-'+job
    assert info['id']+'/1 has status "KernelWorkerStatus.COMPLETE"' in (src/'status').read_text()
    assert info['is_private'] and not any(info[k] for k in ('enable_internet','enable_gpu','enable_tpu'))
    for k in ('is_private','enable_internet','enable_gpu','enable_tpu','id','docker_image'):
        assert info[k]==actual[k],k
    inputs=[f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()]
    assert info['kernel_sources']==inputs
    assert sorted(actual['kernel_sources'])==sorted(v.rsplit('/',1)[0] for v in inputs)

    def code(folder):
        nb=json.loads((folder/info['code_file']).read_bytes())
        return [''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
    assert code(sent)==code(pull)
    raw=base64.b64decode(re.search(r"b64decode\('([^']+)'\)",code(pull)[0])[1])
    assert raw==bundle(job)
    assert digest(src/'mounts.json')==digest(ROOT/'results/phase10-mono-v1/monoone/mounts.json')
    names=BASIC+(() if job=='fsmorigin' else ('sensing.csv','options.csv','returns.csv'))
    folder=OUT/job
    folder.mkdir(exist_ok=True)
    for name in names:
        assert name in (src/'files').read_text()
        shutil.copyfile(src/name,folder/name)
    save(folder/'run.json',dict(id=info['id'],version=1,device='CPU',private=True,internet=False,
         docker=info['docker_image'],status='COMPLETE',inputs=inputs,bundle=sha256(raw).hexdigest(),
         metrics={name:digest(folder/name) for name in names}))


def floor_checks(row,events):
    if row['fresh']!='1':
        return {}
    pre,=[e for e in events if e['kind']=='precheck']
    roi,=[e for e in events if e['kind']=='roi_guard']
    assert pre['allow']=='1' and pre['prior_veto']=='0'
    assert pre['branch'] in ('primary','recovery')
    for key in ('tick','index','views','guard'):
        assert pre[key]==roi[key]
    assert roi['views']=='8' and roi['guard']=='clear'
    # Recovery records the chosen point set, not distances. The independent
    # high-resolution ROI always records both distances, including on recovery.
    for event in ([pre,roi] if pre['branch']=='primary' else [roi]):
        assert all(0<=float(event[k])<=4.5 for k in ('locked_mm','pooled_mm'))
    return dict(branch=pre['branch'],roi_locked_mm=float(roi['locked_mm']),
                roi_pooled_mm=float(roi['pooled_mm']))


def checkjob(job):
    folder=OUT/job
    meta=json.loads((folder/'run.json').read_bytes())
    assert meta['id']=='geekdele/so101-phase109-'+job and meta['version']==1
    assert meta['status']=='COMPLETE' and meta['private'] and not meta['internet'] and meta['device']=='CPU'
    assert meta['inputs']==[f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()]
    required=BASIC+(() if job=='fsmorigin' else ('sensing.csv','options.csv','returns.csv'))
    assert set(meta['metrics'])==set(required)
    assert all(digest(folder/k)==v for k,v in meta['metrics'].items())
    assert digest(folder/'mounts.json')==digest(ROOT/'results/phase10-mono-v1/monoone/mounts.json')
    payload=bundle(job)
    assert sha256(payload).hexdigest()==meta['bundle']
    cfg=json.loads((folder/'setup.json').read_bytes())
    assert (cfg['mujoco'],cfg['hz'],cfg['substeps'],cfg['deadline'])==('3.3.7',30,20,30)
    with ZipFile(io.BytesIO(payload)) as z:
        assert {k:sha256(z.read(k)).hexdigest() for k in z.namelist() if k.endswith('.py')}==cfg['source']
        assert sha256(z.read('fixtures.json')).hexdigest()==cfg['fixtures']
    if job!='fsmorigin':
        # Verify the complete shared dependency tree, including planners and supervisors.
        oracle=cfg['source'].copy()
        oracle.pop('phase109_truthrun.py')
        for name in ('spana','spanb','spanc','spannew','crossbase'):
            parent='phase10-cross-v1' if name=='crossbase' else 'phase10-span-v1'
            prior=json.loads((ROOT/'results'/parent/name/'setup.json').read_bytes())
            prior['source'].pop('phase109_crossbase.py' if name=='crossbase' else 'phase109_spanrun.py')
            assert len(oracle)==170 and prior['source']==oracle
            assert all(prior[k]==cfg[k] for k in ('hz','substeps','mujoco','numpy','scipy','torch'))
    spec=cohort(job)
    assert spec==json.loads((OUT/(job+'.json')).read_bytes())
    expected={str(x['seed']):x for x in spec['items']}
    trials=read(folder/'trials.csv')
    receipts=read(folder/'receipts.csv')
    stamps=defaultdict(list)
    for e in read(folder/'stages.csv'):
        stamps[e['track']].append(e['state'])
    assert len(expected)==len(trials)==len(receipts)==len(stamps)
    key='track' if job=='fsmorigin' else 'original'
    index={r[key]:r for r in receipts}
    sensing=defaultdict(list)
    if key=='original':
        for e in read(folder/'sensing.csv'):
            sensing[e['original']].append(e)
    for row in trials:
        item=expected.pop(row['seed'])
        assert item['initial']==row['initial'] and item['scene']==row['scene']
        assert row['states'].split('|')==stamps[row['track']]
        receipt=index.pop(row[key])
        assert receipt['exact']==receipt['comparisons'] and receipt['samples']==row['steps']
        assert all(len(receipt[h])==64 for h in ('index','manifest','payload'))
        if key=='track':
            assert row['policy']=='A' and row['level']=='0'
        else:
            events=sensing[row['original']]
            assert row['mode']=='all-stock-normal'
            kinds=Counter(e['kind'] for e in events)
            assert kinds['oracle_bin'] and kinds['first']
            if row['selected']=='1':
                assert kinds['oracle_objects']>=3 and kinds['singleton']
            if 'REOBSERVE' in stamps[row['track']]:
                assert kinds['oracle_refresh']
            floor_checks(row,events)
    assert not expected and not index
    return trials


def fields(row):
    flags={k:int(row[k] or 0) for k in (*MEASURES,*INCIDENTS)}
    assert set(flags.values())<={0,1}
    assert row['split']=='diagnostic' and row['group']=='both' and row['shape']=='round_bin'
    assert int(row['steps'])<=18000 and int(row['steps'])//20==int(row['frames'])
    assert flags['recovered']==int(all(flags[k] for k in ('seated60','home15','home','verified','strict_complete')))
    if flags['recovered']:
        assert flags['complete'] and flags['hold'] and not any(flags[k] for k in INCIDENTS[:4])
    flags['arrival_home']=int(all(flags[k] for k in ('hold','seated60','home15','home')))
    if row['stop']=='COMPLETE':
        stop='COMPLETE' if flags['recovered'] else 'complete_failed_'+'_'.join(
            k for k in ('physical','complete','strict','verified','seated60','home15','home') if row[k]!='1')
    else:
        stop=row['reason'] or row['stop']
    return dict(stop=stop,failure=row['failure'],steps=int(row['steps']),elapsed_s=float(row['elapsed']),
                peak_load_n=float(row['peak_load_n'] or 0),peak_pad_n=float(row['peak_pad_n'] or 0),**flags)


def category(stop):
    if stop=='placement_infeasible':
        return 'home'
    if stop=='blind_zone':
        return 'blind'
    if stop=='approach_tamp_unverified':
        return 'plan'
    if stop in ('withdraw_views','complete_failed_strict'):
        return 'late'
    if stop=='COMPLETE':
        return 'success'
    assert stop in ('target_scene','pair_unverified','identity_conflict','retain_unknown',
                    'view_obstacle','glimpse_unverified'),stop
    return 'observation'


def pairs():
    a={r['seed']:r for r in checkjob('fsmorigin')}
    o={r['seed']:r for j in JOBS[1:] for r in checkjob(j)}
    assert len(a)==len(o)==60
    for item,name,r,ref in reference():
        seed=r['seed']
        v=dict(seed=seed,scene=item['scene'],initial=item['initial'],source=name,
               category=category(ref['clean_stop']))
        rows=[a.pop(seed),r,o.pop(seed)]
        for k in ('initial','scene','cube_x','cube_y','cube_yaw','dest_x','dest_y','dest_yaw','draws'):
            assert len({t[k] for t in rows})==1,(seed,k)
        for k in ('cube_x','cube_y','dest_x','dest_y'):
            v[k+'_mm']=1000*float(r[k])
        for method,t in zip(POLICIES,rows):
            v.update({method+'_'+k:x for k,x in fields(t).items()})
        assert v['current_stop']==ref['clean_stop']
        yield v
    assert not a and not o


def contrast(rows,first,last,key):
    counts=Counter((r[first+'_'+key],r[last+'_'+key]) for r in rows)
    lost,gained=counts[1,0],counts[0,1]
    n=lost+gained
    tail=sum(comb(n,j) for j in range(min(lost,gained)+1))
    return dict(before=first,after=last,metric=key,n=len(rows),kept=counts[1,1],gained=gained,
                lost=lost,neither=counts[0,0],delta_pp=(gained-lost)*100/len(rows),
                paired_exact_p=min(1.,2*tail/2**n))


def tables(rows):
    for model in POLICIES:
        yield dict(policy=model,n=len(rows),
                   **{k:max(r[model+'_'+k] for r in rows) for k in ('peak_pad_n','peak_load_n')},
                   **{key:sum(r[model+'_'+key] for r in rows)
                 for key in (*MEASURES,'arrival_home',*INCIDENTS,'steps','elapsed_s')})


def transitions(rows):
    for group in ('home','blind','plan','observation','late','success'):
        part=[r for r in rows if r['category']==group]
        yield dict(category=group,n=len(part),**{k:sum(r[k] for r in part) for k in (
            'original_recovered','current_recovered','oracle_selected','oracle_plan','oracle_hold',
            'oracle_transfer','oracle_arrival_home','oracle_recovered')})


def geometry(base,r):
    if r['reason']=='approach_tamp_unverified':
        result=proof(base,r['seed'])
        assert result['rate']==0 and result['initial']+result['envelope']==result['records']
        if result['initial']:
            assert result['best_start_mm']<0
        if result['envelope']:
            assert result['max_gap_mm']<0
        return dict(source=base.name,**result)
    if r['reason']=='placement_infeasible':
        first,=[v for v in read(base/'sensing.csv') if v['original']==r['original'] and v['kind']=='first']
        result=evaluate([float(first[k]) for k in ('center_x','center_y')],
                        *[float(first[k]) for k in ('pan_start','radius_mm','pad_mm')])
        assert abs(result['home_upper_mm']-float(first['home_upper_mm']))<1e-6 and result['home_upper_mm']<0
        return dict(source=base.name,seed=r['seed'],home_upper_mm=result['home_upper_mm'])
    return None


def plan_evidence():
    for _,source,r,_ in reference():
        base=ROOT/'results'/('phase10-cross-v1' if source=='crossbase' else 'phase10-span-v1')/source
        result=geometry(base,r)
        if result:
            yield result


def information(rows):
    # Always export the original frontal verdict alongside the substituted one.
    # Also count only completions with a clear native frontal check, post hoc.
    by_seed={v['seed']:v for v in rows}
    for job in JOBS[1:]:
        base=OUT/job
        log=defaultdict(list)
        for e in read(base/'sensing.csv'):
            log[e['original']].append(e)
        for r in read(base/'trials.csv'):
            pair=by_seed.pop(r['seed'])
            events=log[r['original']]
            first,=[e for e in events if e['kind']=='first']
            assert float(first['required_mm'])==131.
            assert abs(float(first['center_x'])-float(r['dest_x']))<1e-9
            assert abs(float(first['center_y'])-float(r['dest_y']))<1e-9
            native=[e['native_status'] for e in events if e['kind']=='oracle_refresh']
            if pair['oracle_recovered']:
                assert len(native)==1
            entry=geometry(base,r) or dict(source=job,seed=r['seed'])
            entry.pop('home_upper_mm',None)
            yield dict(category=pair['category'],current_stop=pair['current_stop'],
                       oracle_stop=pair['oracle_stop'],home_upper_mm=float(first['home_upper_mm']),
                       native_refresh='|'.join(native),with_native_refresh=int(
                       pair['oracle_recovered'] and native==['front']),**entry)
    assert not by_seed


def denominators():
    mono=ROOT/'results/phase10-mono-v1'
    table={r['seed']:r for r in read(mono/'paired.csv')}
    for variant in ('random','positive'):
        for name in ('roi','glimpse','twin','span','cross','mono'):
            fixture=mono.parent/f'phase10-{name}-v1/fixtures.json'
            ids=[str(r['seed']) for r in json.loads(fixture.read_bytes())[variant]]
            assert len(ids)==len(set(ids))==12
            yield dict(source=name,group=variant,first=ids[0],last=ids[-1],
                       included=int(variant=='random' and name!='mono'),n=len(ids),
                       single=sum(int(table[k]['recovered']) for k in ids),
                       dual=sum(int(table[k]['prior_recovered']) for k in ids))


def floors(seeds):
    for folder in [OUT/j for j in JOBS[1:]]+[
            ROOT/'results/phase10-span-v1'/s for s in ('spana','spanb','spanc','spannew')]+[
            ROOT/'results/phase10-cross-v1/crossbase']:
        oracle=folder.parent==OUT
        events=defaultdict(list)
        for e in read(folder/'sensing.csv'):
            events[e['original']].append(e)
        for row in read(folder/'trials.csv'):
            result=floor_checks(row,events[row['original']])
            if result and row['seed'] in seeds:
                yield dict(policy='oracle' if oracle else 'current',source=folder.name,seed=row['seed'],**result)


def outputs():
    rows=list(pairs())
    checks=list(floors({r['seed'] for r in rows}))
    assert Counter((r['policy'],r['seed']) for r in checks)==Counter(
        (p,r['seed']) for p in POLICIES[1:] for r in rows if r[p+'_fresh'])
    return {'paired':rows,'information':list(information(rows)),'floors':checks,'totals':list(tables(rows)),'changes':list(transitions(rows)),
            'contrasts':[contrast(rows,b,a,k) for b,a in zip(POLICIES,POLICIES[1:])
                         for k in ('selected','plan','hold','transfer','arrival_home','complete','recovered')],
            'certificates':list(plan_evidence()),'denominators':list(denominators())}


if __name__=='__main__':
    if len(sys.argv)>1:
        for job in sys.argv[2:] or JOBS:
            collect(Path(sys.argv[1]),job)
            print(job,len(checkjob(job)))
    if len(sys.argv)==1 or len(sys.argv)==2:
        for name,data in outputs().items():
            write(OUT/(name+'.csv'),data)
