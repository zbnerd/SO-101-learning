"""Validate immutable safety records and tabulate both denominators after completion."""
from collections import Counter,defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from so101_shoulder_check import check,xy,GROUPS
from phase109_gapset import (ROOT,OUT,PAIR,RAW,GAP_DEV,GAP_TEST,read,digest,specs,calibration,
                             bundle,write,collect,SOURCES,measured_parents,contact_parents)
from phase109_pairset import reference
from phase109_pairscore import fields,floor_checks,contrast,MEASURES,INCIDENTS


def verify(job):
    folder=OUT/job
    meta=json.loads((folder/'run.json').read_bytes())
    assert meta['private'] and not meta['internet'] and meta['device']=='CPU' and meta['version']==1
    assert meta['id']=='geekdele/so101-phase109-'+job and meta['status']=='COMPLETE'
    assert all(digest(folder/k)==v for k,v in meta['metrics'].items())
    payload=bundle(job)
    assert sha256(payload).hexdigest()==meta['bundle']
    with ZipFile(io.BytesIO(payload)) as z:
        if job in ('panlogs','pancamera','gapcontact'):
            parents=contact_parents() if job=='gapcontact' else measured_parents()
            assert meta['inputs']==[v['source'] for v in parents.values()]
            assert json.loads(z.read('parents.json'))==json.loads((folder/'inputs.json').read_bytes())
            return
        assert meta['inputs']==[f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()]
        assert set(meta['metrics'])==set(RAW)
        assert digest(folder/'mounts.json')==digest(PAIR/'fsmorigin/mounts.json')
        setup=json.loads((folder/'setup.json').read_bytes())
        assert (setup['mujoco'],setup['substeps'],setup['hz'],setup['deadline'])==('3.3.7',20,30,30)
        assert setup['source']=={k:sha256(z.read(k)).hexdigest() for k in z.namelist() if k.endswith('.py')}
        common=json.loads((ROOT/'results/phase10-span-v1/spana/setup.json').read_bytes())['source']
        common.pop('phase109_spanrun.py')
        assert len(common)==170
        assert all(setup['source'][k]==v for k,v in common.items())
        assert set(setup['source'])-set(common)=={'phase109_gaprun.py','phase109_metrology.py'}
        assert setup['fixtures']==sha256(z.read('fixtures.json')).hexdigest()
        return json.loads(z.read('fixtures.json'))


def records(jobs):
    specs_by_job=dict(specs())
    for job in jobs:
        cfg=verify(job)
        assert cfg==specs_by_job[job]
        src=OUT/job
        items={str(x['seed']):x for x in cfg['items']}
        audit={r['seed']:r for r in read(src/'audit.csv')}
        traces=defaultdict(list)
        stages=defaultdict(list)
        for e in read(src/'sensing.csv'):
            traces[e['original']].append(e)
        for e in read(src/'stages.csv'):
            stages[e['original']].append(e['state'])
        receipts={r['original']:r for r in read(src/'receipts.csv')}
        for r in read(src/'trials.csv'):
            s=r['seed']
            item=items.pop(s)
            a=audit.pop(s)
            receipt=receipts.pop(r['original'])
            assert r['mode']=='all-stock-normal' and r['scene']==item['scene']
            assert a['samples']==r['steps']==receipt['samples']
            assert receipt['exact']==receipt['comparisons'] and len(receipt['payload'])==64
            assert r['states'].split('|')==stages[r['original']]
            info=fields(r)
            events=traces[r['original']]
            info.update(floor_checks(r,events))
            first=[e for e in events if e['kind']=='first' and e.get('required_mm')]
            for e in first:
                expected=max(105,float(e['measured_r_mm']))+cfg['extra_mm']+10+float(e['sigma_mm'])
                assert abs(float(e['required_mm'])-expected)<1e-6
            info.update(source=job,contacts=int(a['robot_bin_contacts']),peak_mm=float(a['peak_mm']) if a['peak_mm'] else '',
                        wall_mm=float(a['box_wall_lower_mm']),first_mm=first[0]['required_mm'] if first else '')
            yield s,r,info
        assert not items and not audit and not receipts


def dev_safety():
    rows=list(records(GAP_DEV))
    static={r['seed']:r for r in read(OUT/'dev_static.csv')}
    old={r['seed']:r for r in read(PAIR/'paired.csv')}
    assert len(rows)==len(static)==len(old)==60
    for s,r,d in rows:
        assert old.pop(s)['initial']==r['initial']==static[s]['initial']
        assert not any(d[k] for k in ('contacts','collision','unexpected','drop','wrong')),(s,d)
        if int(static[s]['contacts']):
            assert d['steps']==0
        if d['steps']:
            assert d['wall_mm']>0
    print('dev',len(rows),Counter(d['stop'] for _,_,d in rows),
          'peak',max(d['peak_mm'] or 0 for _,_,d in rows),'initial contacts',sum(int(x['contacts'])>0 for x in static.values()))


def visibility():
    verify('panlogs')
    verify('pancamera')
    meta=read(OUT/'panlogs/pixels.csv')
    frames=read(OUT/'pancamera/coverage.csv')
    front=read(OUT/'pancamera/front.csv')
    table={(e['seed'],e['camera'],e['object']):e for e in meta}
    assert len(table)==len(meta)==2*len(frames)
    assert len({(e['seed'],e['camera']) for e in frames})==len(frames)
    records=[]
    for e in frames:
        seed,camera=e['seed'],e['camera']
        block,rim=[table[seed,camera,name] for name in ('block','round_bin')]
        assert e['visible']==block['pixels'] and int(e['outside'])==0
        assert int(e['component'])<=int(e['usable'])<=int(e['visible'])<=int(e['potential'])
        ready=block['label']=='block' and block['status']=='visible'
        both=ready and rim['label']=='round_bin' and rim['status']=='visible'
        full=int(e['potential'])>0 and e['potential']==e['visible']
        records.append(dict(**e,full=int(full),block_ready=int(ready),pair_visible=int(both),
                            correct=int(block['label']=='block'),class_name=block['label'],
                            block_status=block['status'],confidence=block['confidence'],iou=block['iou'],
                            bin_label=rim['label'],bin_status=rim['status'],bin_iou=rim['iou']))
    rows=[]
    for r in read(PAIR/'paired.csv'):
        if r['category']!='observation':
            continue
        s=r['seed']
        subset=[v for v in records if v['seed']==s]
        best=max(subset,key=lambda v:(int(v['visible'])/max(1,int(v['potential'])),int(v['visible'])))
        a=[e for e in front if e['seed']==s]
        assert (len(a)==1)==(r['current_stop']=='view_obstacle')
        simultaneous=sum(v['pair_visible'] for v in subset)
        if a:
            reason='frontal_obstacle'
        elif max(int(v['component']) for v in subset)<5:
            reason='below_component'
        elif not any(v['correct'] for v in subset):
            reason='misclassified'
        elif not any(v['block_ready'] for v in subset):
            reason='block_unconfirmed'
        elif not simultaneous:
            reason='no_visible_pair'
        else:
            reason='mixed_evidence'
        rows.append(dict(seed=s,stop=r['current_stop'],oracle=r['oracle_stop'],group=reason,
                         frames=len(subset),full=sum(v['full'] for v in subset),
                         possible=best['potential'],seen=best['visible'],component=best['component'],
                         correct=sum(v['correct'] for v in subset),visible=sum(v['block_ready'] for v in subset),
                         pair=simultaneous,labels='|'.join(sorted({v['class_name'] for v in subset})),
                         high=a[0]['nearby'] if a else '',rim=a[0]['rim_band'] if a else ''))
    return rows,records


def pairs(part,nominal):
    static={r['seed']:r for r in read(OUT/(part+'_static.csv'))}
    if part=='dev':
        tracks={r['seed']:r for r in read(OUT/'panlogs/tracking.csv') if r['part']=='development'}
        old={r['seed']:(r,dict(fields(r),source=name,peak_mm=tracks[r['seed']]['peak_mm']))
             for _,name,r,_ in reference()}
        jobs=GAP_DEV
    else:
        old={s:(r,d) for s,r,d in records(GAP_TEST[:2])}
        jobs=GAP_TEST[2:]
    new={s:(r,d) for s,r,d in records(jobs)}
    assert len(old)==len(new)==len(static)==60
    for s in sorted(new):
        a,b=old[s],new[s]
        t=static[s]
        assert all(a[0][k]==b[0][k] for k in ('cube_x','cube_y','dest_x','dest_y','cube_yaw','dest_yaw','draws'))
        assert all(a[0][k]==b[0][k]==t[k] for k in ('scene','initial','seed'))
        row=dict(part=part,seed=s,scene=t['scene'],initial=t['initial'],initial_contacts=int(t['contacts']),
                 initial_box_lower_mm=float(t['box_lower_mm']))
        row.update({k+'_mm':float(a[0][k])*1000 for k in ('cube_x','cube_y','dest_x','dest_y')})
        for radius in (131,nominal,117,104.5):
            row['proxy_'+str(radius)]=check(xy(row,'cube'),xy(row,'dest'),radius)
        for key,(t0,data) in [('baseline',a),('candidate',b)]:
            row.update({key+'_'+k:v for k,v in data.items()})
        if part=='dev':
            ref,=[v for v in read(PAIR/'paired.csv') if v['seed']==s]
            row['oracle_prior']=int(ref['oracle_recovered'])
            assert row['baseline_recovered']==int(ref['current_recovered'])
        yield row


def count(rows,policy,group):
    def column(k):
        return [v[policy+'_'+k] for v in rows]
    n=len(rows)
    moved=[r for r in rows if r[policy+'_steps']>0]
    out=dict(part=rows[0]['part'],group=group,policy=policy,n=n,executed=len(moved),
             initial_overlap=sum(r['initial_contacts']>0 for r in rows),
             moved_initial_overlap=sum(r['initial_contacts']>0 for r in moved))
    for k in (*MEASURES,'arrival_home',*INCIDENTS,'steps','elapsed_s'):
        out[k]=sum(column(k))
    for k in ('peak_load_n','peak_pad_n','peak_mm'):
        out[k]=max((float(v) for v in column(k) if v!=''),default='')
    out['percent']=100*out['recovered']/n
    if policy+'_contacts' in rows[0]:
        out['robot_bin_contacts']=sum(column('contacts'))
        out['min_moving_wall_mm']=min((v[policy+'_wall_mm'] for v in moved),default='')
        out['over_tracking_budget']=sum(float(v[policy+'_peak_mm'])>3 for v in moved)
    return out


def summaries(parts):
    cfg,quantiles=calibration()
    assert cfg==json.loads((OUT/'freeze.json').read_bytes())
    assert read(OUT/'quantiles.csv')==[{k:str(v) for k,v in d.items()} for d in quantiles]
    nominal=cfg['nominal_mm']
    table={k:[] for k in ('paired','results','contrasts','geometry','stops')}
    for part in parts:
        rows=list(pairs(part,nominal))
        table['paired'].extend(rows)
        for radius in (131,nominal,117,104.5):
            for key in GROUPS:
                group=[r for r in rows if r['proxy_'+str(radius)]==key]
                table['geometry'].append(dict(part=part,need_mm=radius,group=key,n=len(group),
                    baseline=sum(r['baseline_recovered'] for r in group),
                    candidate=sum(r['candidate_recovered'] for r in group),
                    oracle_prior=sum(r['oracle_prior'] for r in group) if part=='dev' else ''))
        for name,subset in [('all',rows),('passable',[r for r in rows if r['proxy_'+str(nominal)]=='passable']),
                            ('old_passable',[r for r in rows if r['proxy_131']=='passable']),
                            ('added',[r for r in rows if r['proxy_131']!='passable' and
                                                    r['proxy_'+str(nominal)]=='passable'])]:
            if not subset:
                continue
            for policy in ('baseline','candidate'):
                table['results'].append(count(subset,policy,name))
            for key in ('plan','hold','transfer','arrival_home','recovered'):
                table['contrasts'].append(dict(part=part,group=name,**contrast(subset,'baseline','candidate',key)))
        groups=Counter((r['baseline_stop'],r['candidate_stop']) for r in rows)
        table['stops'].extend(dict(part=part,before=i,after=j,n=n) for (i,j),n in sorted(groups.items()))
    assert len({r['scene'] for r in table['paired']})==60*len(parts)
    assert len({r['seed'] for r in table['paired']})==60*len(parts)
    return table


if __name__=='__main__':
    if '--dev' in sys.argv:
        dev_safety()
        sys.exit(0)
    tables=summaries(['dev'] if '--pilot' in sys.argv else ['dev','test'])
    tables['visibility'],tables['frames']=visibility()
    for k,v in tables.items():
        write(OUT/(k+'.csv'),v)
    for r in tables['results']:
        print(r['part'],r['group'],r['policy'],r['recovered'],r['n'],r['collision'])
