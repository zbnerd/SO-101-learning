"""Phase 10.4–6. Disjoint allocation and offline CPU notebook assembly."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import sys
from dataclasses import replace
from unittest.mock import patch
from phase09_pair_protocol import fingerprint, JOBS, START, layout, RESERVED
from phase10_rpl_notebook import CORE, R, ROOT, OLD, compact, notebook, rename, load, save, digest

OUT = ROOT/'results/phase10-affordance-v1'
FROZEN = '901557aac9373fff2aed27098e5a9e1117febf10'
HARD = ('self_hide','partial','obstacle','carry','edge','noise','appearance','unknown',
        'occupied','missing','extrinsic','absent')


def row(group, seed, split, case='base'):
    with patch.dict(START,{group:seed}):
        scene = layout(group,seed)
    original = fingerprint(scene)
    if case=='self_hide':
        scene=replace(scene,dest=(.211,-.048,0.))
    if case=='edge':
        scene=replace(scene,cube=(.275,.012,0.))
    return dict(seed=seed,group=group,split=split,case=case,scene=fingerprint(scene),original=original)


def check(rows):
    for k in ('seed','scene','original'):
        assert len({r[k] for r in rows})==len(rows)
    seeds={str(r['seed']).encode() for r in rows}
    prints={r[k].encode() for r in rows for k in ('scene','original')}
    assert not any(int(v) in RESERVED for v in seeds)
    count=0
    for p in (ROOT/'results').rglob('*'):
        if p.suffix not in ('.csv','.json','.jsonl') or p.is_dir():
            continue
        data=p.read_bytes()
        if re.search(rb'(?<![a-zA-Z0-9.])46[1-5]\d{4}(?![a-zA-Z0-9])',data):
            assert seeds.isdisjoint(re.findall(rb'(?<![a-zA-Z0-9.])46[1-5]\d{4}(?![a-zA-Z0-9])',data)),p
        assert prints.isdisjoint(re.findall(rb'[0-9a-f]{64}',data)),p
        count+=1
    return count


def allocate():
    path=OUT/'allocation.json'
    if path.exists():
        raise FileExistsError(path)
    jobs={'aff-probe':[row(g,4611000+1000*i+j,'development') for j in range(2) for i,g in enumerate(JOBS)]}
    jobs['aff-hard']=[row('narrow',4631000+10*i+j,'diagnostic',c) for i,c in enumerate(HARD) for j in range(2)]
    rows=[row(g,4621000+1000*i+j+i%2,'train' if j<100 else 'validation') for j in range(125)
          for i,g in enumerate(JOBS)]
    assert Counter((r['split'],r['seed']%2) for r in rows)=={(s,i):n for s,n in [('train',200),('validation',50)] for i in range(2)}
    for i,letter in enumerate('abc'):
        jobs['aff-data-'+letter]=[r for j,r in enumerate(rows) if (j//4)%3==i]
    n=check(sum(jobs.values(),[]))
    save(path,dict(jobs=jobs,base=FROZEN,excluded_files=n,features='10b v1',sources=code(),
         scope='observation only; no pick or place labels',hz=[600,30],deadline=30,
         criteria=dict(wrong=0, dispatch=0, pupil='rank only',max_requests=3,selection='validation only')))


def code():
    return {p.name:digest(p) for p in [R/'phase10_aff_capture.py',R/'phase10_aff_views.py']}


def build(base, work, job):
    live=job.startswith('aff-test') or job=='aff-live'
    path=OUT/('live.json' if job=='aff-live' else 'freeze.json' if live else 'allocation.json')
    cfg=load(path)
    assert cfg['sources']==code() and (job in cfg['jobs'] or job=='aff-turn')
    folder=work/job
    config=work/('config-'+job)/'records.json'
    save(config,dict(commit=FROZEN,source={'allocation.json':digest(path),**code()},
                     environment=load(OLD/'records.json')['environment']))
    files=[R/('phase09_'+s+'.py') for s in CORE]+[path,config,R/'phase10_aff_views.py']
    program='phase10_aff_capture'
    inputs=[]
    if job=='aff-turn':
        files.append(R/'phase10_aff_capture.py')
        program='phase10_aff_turn'
    if live:
        assert cfg['live']==digest(R/'phase10_aff_live.py') and cfg['modules']['phase10_aff_decide']==digest(R/'phase10_aff_decide.py')
        files.extend([R/'phase10_aff_capture.py',R/'phase10_aff_decide.py'])
        inputs=[cfg['model_input']]
        program='phase10_aff_live'
        allocation=config.with_name('allocation.json')
        allocation.write_bytes(path.read_bytes())
        files[files.index(path)]=allocation
    notebook(base,folder,job,program,files,inputs)
    rename(folder, job)
    meta=folder/'kernel-metadata.json'
    info=load(meta)
    old=folder/info['code_file']
    book=load(old)
    compact(book)
    slug='so101-rpl-'+job
    info.update(id='geekdele/'+slug,title='SO101 RPL '+job.title(),code_file=slug+'.ipynb')
    info['kernel_sources']=[s for s in info['kernel_sources'] if '4367-offline' not in s]
    assert info['is_private'] and not info['enable_gpu'] and not info['enable_internet']
    book['cells'][0]['source']='# Phase 10.4 · 관측 행동 분기 '+job+'\n관측과 팔 이동의 안전 검증을 분리한다. 파지 명령을 발행하지 않는다.'
    save(meta,info)
    (folder/info['code_file']).write_text(json.dumps(book,ensure_ascii=False,separators=(',',':')))
    old.unlink()


if __name__=='__main__':
    if sys.argv[1]=='allocate':
        allocate()
    else:
        build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
