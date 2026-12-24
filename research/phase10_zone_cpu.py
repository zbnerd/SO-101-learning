"""10.7/8 private CPU notebooks. No submission, data conversion or rollouts locally."""
from pathlib import Path
import csv
import json
import re
import sys
from phase10_aff_cpu import (OUT as PRIOR, row, JOBS, RESERVED, ROOT, R, OLD, CORE,
                             notebook, rename, compact, save, load, digest)

OUT = ROOT/'results/phase10-spatial-v1'
BASE = '26daf6566ea7d41c4e9984396e23133306d078a4'


def exclude(rows):
    seeds={str(r['seed']).encode() for r in rows}
    scenes={r['scene'].encode() for r in rows}
    assert len(rows)==len(seeds)==len(scenes)
    assert not any(int(s) in RESERVED for s in seeds)
    count=0
    for p in (ROOT/'results').rglob('*'):
        if p.suffix not in ('.csv','.json','.jsonl') or p.is_dir():
            continue
        blob=p.read_bytes()
        conflicts=seeds.intersection(re.findall(rb'(?<![a-zA-Z0-9.])48\d{5}(?![a-zA-Z0-9])',blob))
        if conflicts:
            assert p.suffix=='.csv',p
            # File sizes in older evidence ledgers may also be seven-digit integers.
            with p.open() as fp:
                for cells in csv.DictReader(fp):
                    for col,value in cells.items():
                        if value and any(k.decode() in value for k in conflicts):
                            assert col in ('bytes','size'), (p,col)
            print('Checked byte counts',p,len(conflicts))
        assert scenes.isdisjoint(re.findall(rb'[0-9a-f]{64}',blob)),p
        count+=1
    return count


def audit():
    def keys(pattern, reason=None):
        ids=set()
        for path in PRIOR.glob(pattern):
            with path.open() as fp:
                ids.update(int(r['seed']) for r in csv.DictReader(fp)
                           if reason is None or r['reason']==reason)
        return ids
    dev=keys('aff-turn/turns.csv')
    test=keys('aff-test-*/baseline.csv','blind_zone')
    assert len(dev)==114 and len(test)==19 and not dev & test
    rows=[dict(r,split='posthoc' if r['seed'] in test else 'archive')
          for name in ('allocation','freeze') for part in load(PRIOR/(name+'.json'))['jobs'].values()
          for r in part if r['seed'] in dev|test]
    assert len(rows)==len({r['seed'] for r in rows})==133
    return rows


def hard_cases(first,n,split):
    # Enrich axial bins close to the base. No outcome, gate or independent data filter.
    from phase09_sight_protocol import START,layout
    from unittest.mock import patch
    out=[]
    for g in ('bin','both'):
        for parity in (0,1):
            found=0
            for seed in range(first+1000*int(g=='both')+parity,first+1000*(1+int(g=='both')),2):
                with patch.dict(START,{g:seed}):
                    x,y,_=layout(g,seed).dest
                if .177<=x<.223 and abs(y)<.075:
                    out.append(row(g,seed,split))
                    found+=1
                    if found==n:
                        break
            assert found==n
    return out


def functions():
    return ['aff_views','zone_map','zone_graph','zone_control','aff_live','aff_decide','aff_metrics',
            'aff_capture','zone_net','zone_route','zone_search','zone_fit','zone_views',
            'zone_sweep','zone_policy']


def config_for(labels):
    report=load(OUT/'zo-fit/runtime.json')
    previous=load(PRIOR/'freeze.json')
    assert report['fit']==500 and report['val']==100 and report['positive']>0
    for module,h in report['config']['sources'].items():
        assert digest(R/(module+'.py'))==h
    assert previous['modules']['phase10_aff_decide']==digest(R/'phase10_aff_decide.py')
    assert previous['live']==digest(R/'phase10_aff_live.py')
    return dict(labels=list(labels),hz=[600,30],limit=30,margin_mm=8,method=previous['method'],
                weight=previous['weight'],prior=previous['model_input'],weights=report['weights'],
                fit='geekdele/so101-rpl-zo-fit/1',model=803,max_proposals=4,
                safety_policy='unchanged independent supervisor, no teacher inputs')


def development(job):
    from phase10_aff_collect import rows
    saved=load(OUT/'zo-proof.json')
    development=saved['jobs']['zo-proof']
    identified={int(r['seed']):r for r in rows(OUT/'zo-bank/scenes.csv')}
    val=load(OUT/'zo-bank.json')['jobs']['zo-bank']
    # First two validation scenes per group plus four near-base diagnostics, no outcome filter.
    shadow=[x for x in val if x['split']=='validation'][:8]
    for g in ('bin','both'):
        for flip in (0,1):
            shadow.append(next(x for x in val if x['split']=='diagnostic' and x['group']==g
                               and x['seed']%2==flip))
    assert len(shadow)==len({x['seed'] for x in shadow})==12
    return dict(base=BASE,jobs={job:development},safety_first=saved['safety_first'],safety=saved['safety'],
                control='zo-proof',reuse=digest(OUT/'zo-proof.json'),scope='development only',
                shadow=[dict(x,parent=identified[x['seed']]['parent']) for x in shadow],
                **config_for('BDEFGHI'))


def plan(job):
    dest=OUT/(job+'.json')
    if dest.exists():
        return load(dest)
    if job=='zo-probe':
        items=[row(g,4811000+1000*i+j,'pilot') for j in range(4) for i,g in enumerate(JOBS)]
        checked=exclude(items)
        items+=audit()
    elif job=='zo-dev':
        save(dest,development(job))
        return load(dest)
    elif job=='zo-recheck':
        from phase10_aff_collect import rows
        dev=load(OUT/'zo-dev.json')
        trained={r['name']:r['sha'] for r in rows(OUT/'zo-verify/snapshots.csv') if r['epoch']=='30'}
        assert len(trained)==8
        save(dest,dict(base=BASE,trained=trained,hz=[600,30],limit=30,margin_mm=8,
                       shadow=dev['shadow'],scope='preview only',jobs={job:dev['shadow']}))
        return load(dest)
    elif job=='zo-proof':
        # Same fixture law, fresh development samples. No selection by 10.6 outcomes.
        items=[row(g,4841000+1000*i+j,'validation') for j in range(4) for i,g in enumerate(JOBS)]
        items+=hard_cases(4851000,5,'diagnostic')
        safety=[row('narrow',4861000+j,'diagnostic') for j in range(14)]
        checked=exclude(items+safety)
        save(dest,dict(base=BASE,excluded_files=checked,jobs={job:items},safety_first=4861000,
                       labels=['A','C'],hz=[600,30],limit=30,margin_mm=8,
                       safety=safety,scope='development only',negative_stop=True))
        return load(dest)
    elif job=='zo-bank':
        assert (OUT/'zo-probe/run.json').exists()
        items=[row(g,4821000+1000*i+j+i%2,'train' if j<125 else 'validation')
               for j in range(150) for i,g in enumerate(JOBS)]
        items+=hard_cases(4831000,12,'diagnostic')
        checked=exclude(items)
    else:
        raise KeyError(job)
    save(dest,dict(base=BASE,excluded_files=checked,jobs={job:items},hz=[600,30],limit=30,
                   margin_mm=8,teacher='offline only',history='no fitting or selection'))
    return load(dest)


def build(base,work,job):
    data=plan(job)
    folder=work/job
    config=work/('config-'+job)/'records.json'
    alloc=config.with_name('allocation.json')
    save(alloc,data)
    program='phase10_zone_roll'
    inputs=[]
    extras=['aff_views','aff_capture','aff_turn','zone_map']
    if data.get('weights'):
        program='phase10_zone_loop'
        extras=functions()
        inputs=[data['fit']]+([data['prior']] if 'B' in data['labels'] else [])
    if job=='zo-proof':
        program='phase10_zone_loop'
        extras=['aff_views','zone_map','zone_graph','zone_control']
    if job=='zo-recheck':
        program='phase10_zone_recheck'
        extras=functions()
        inputs=['geekdele/so101-rpl-zo-dual/2']
    if job=='zo-bank':
        program='phase10_zone_bank'
        extras+=['zone_roll','zone_graph','zone_views']
    files=[R/('phase09_'+s+'.py') for s in CORE+([] if program=='phase10_zone_loop' else
                                              ['pitch_yblind','pitch_yclear'])]
    if data.get('weights'):
        files+=[R/'phase09_pitch_yblind.py',R/'phase09_real_models.py']
    if job=='zo-recheck':
        files+=[R/'phase09_real_models.py']
    files+=[R/('phase10_'+s+'.py') for s in extras]
    checks={f.name:digest(f) for f in files+[alloc,R/(program+'.py')]}
    if data.get('scope')=='locked evaluation':
        assert digest(alloc)==load(OUT/'evaluation.json')['manifests'][job]
        assert data['sources']=={k:h for k,h in checks.items() if k!='allocation.json'}
    save(config,dict(commit=BASE,source=checks,environment=load(OLD/'records.json')['environment']))
    notebook(base,folder,job,program,files+[alloc,config],inputs)
    rename(folder,job)
    meta=folder/'kernel-metadata.json'
    info=load(meta)
    old=folder/info['code_file']
    book=load(old)
    compact(book)
    slug='so101-rpl-'+job
    info.update(id='geekdele/'+slug,title='SO101 RPL '+job.title(),code_file=slug+'.ipynb')
    info['kernel_sources']=[s for s in info['kernel_sources'] if '4367-offline' not in s]
    assert info['is_private'] and not info['enable_gpu'] and not info['enable_internet']
    book['cells'][0]['source']='# Phase 10.7·8 '+job+'\n출발 자세와 경로 검사, 후보 추천과 실행을 분리한다.'
    save(meta,info)
    (folder/info['code_file']).write_text(json.dumps(book,ensure_ascii=False,separators=(',',':')))
    old.unlink()


if __name__=='__main__':
    if sys.argv[1]=='plan':
        print(len(plan(sys.argv[2])['jobs'][sys.argv[2]]))
    else:
        build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
