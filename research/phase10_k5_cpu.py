"""ICROS confirmation. Prepare the immutable pair list before issuing any jobs."""
from collections import Counter
from pathlib import Path
import json
import re
import sys
from phase10_loop_cpu import (OUT as OLD_RUN, FINAL, LIB, R, ROOT, OLD, JOBS, WEIGHTS, YOLO, VISION_INPUTS,
                              read, load, save, digest, sources, fresh, notebook, rename, compact)

OUT=ROOT/'results/phase10-k5-v1'
FIG=ROOT/'figures/phase10/k5'
FROZEN=OUT/'manifest.json'
PROGRAM=R/'phase10_k5_roll.py'
BASE='901557aac9373fff2aed27098e5a9e1117febf10'


def exclude(items):
    seeds={str(x['seed']).encode() for x in items}
    geometries={x['scene'].encode() for x in items}
    assert len(seeds)==len(geometries)==120
    hits=Counter()
    for p in sorted((ROOT/'results').rglob('*')):
        if p.suffix not in ('.csv','.json','.jsonl') or p.is_dir():
            continue
        data=p.read_bytes()
        if b'471' in data:
            assert seeds.isdisjoint(re.findall(rb'(?<![a-zA-Z0-9.])471[1-4]0[0-2][0-9](?![a-zA-Z0-9])',data)),p
        assert geometries.isdisjoint(re.findall(rb'[0-9a-f]{64}',data)),p
        hits[p.relative_to(ROOT/'results').parts[0]]+=1
    return hits


def freeze():
    if FROZEN.exists():
        raise FileExistsError(FROZEN)
    original=load(FINAL)
    assert original['sources']==sources()
    history={}
    old_items=[]
    for name,block in original['jobs'].items():
        root=OLD_RUN/name
        checks=load(root/'run.json')['sha256']
        for f in ('trials.csv','runtime.json','observations.csv','receipts.csv'):
            assert digest(root/f)==checks[f]
        assert load(root/'runtime.json')['weight']==original['weight']
        for r in read(root/'trials.csv'):
            assert r['initial']==history.setdefault(int(r['seed']),r['initial'])
        old_items.extend(block)
    old_items.sort(key=lambda x:(x['seed']%1000,x['group']))
    fresh_items=fresh(4711000,30)
    audits=exclude(fresh_items)
    jobs={f'k5-{key}':[] for key in 'abc'}
    for i,(u,v) in enumerate(zip(old_items,fresh_items,strict=True)):
        # Split pairs of alternating shapes together. Alternate order within each shape.
        j=i//4
        g=JOBS.index(v['group'])
        first=(j//2+g+j%2)%2
        job=list(jobs)[(j//2)%3]
        jobs[job].extend([dict(u,cohort='historical',arms=['C'],prior=history[u['seed']]),
                          dict(v,cohort='confirmation',arms=list('AC' if not first else 'CA'))])
    batch=sum(jobs.values(),[])
    assert len(batch)==len({x['scene'] for x in batch})==len({x['seed'] for x in batch})==240
    for b in jobs.values():
        assert sum(len(x['arms']) for x in b)==120
        assert Counter((x['cohort'],x['group'],x['seed']%2) for x in b)=={
            (part,g,i):5 for part in ('historical','confirmation') for g in JOBS for i in range(2)}
    assert Counter((x['group'],x['arms'][0]) for x in batch if x['cohort']=='confirmation')=={
        (g,c):15 for g in JOBS for c in 'AC'}
    peak=max(int(x['size']) for name in original['jobs'] for x in read(OLD_RUN/name/'receipts.csv'))*120
    assert peak<10**10
    save(FROZEN,dict(base=BASE,previous=digest(FINAL),program=digest(PROGRAM),sources=sources(),
        excluded_files=audits,weight=original['weight'],signature=original['signature'],source=WEIGHTS,
        labels=['A','C'],kernel=[5,5],iterations=1,input_hw=[96,128],confidence=.25,rim=.96,
        center_m=.004,hz=[600,30],deadline=30,primary='confirmation C minus A, complete',
        interval='paired Newcombe score, Wilson marginal 95%',test='two-sided exact McNemar',
        history='C is live K5, compare to archived A and C (K3), post hoc',
        jobs=jobs,train=False,peak_bytes=peak))
    print(digest(FROZEN),sum(audits.values()),peak)


def build(base,work,job):
    spec=load(FROZEN)
    assert spec['program']==digest(PROGRAM) and sources()==spec['sources'] and job in spec['jobs']
    folder=work/job
    config=work/('config-'+job)/'allocation.json'
    save(config,spec)
    assert digest(config)==digest(FROZEN)
    records=config.with_name('records.json')
    save(records,dict(commit=BASE,source={'allocation.json':digest(config),PROGRAM.name:digest(PROGRAM)},
         environment=load(OLD/'records.json')['environment']))
    notebook(base,folder,job,PROGRAM.stem,[*LIB,R/'phase10_loop_roll.py',config,records],VISION_INPUTS+[WEIGHTS])
    rename(folder,job)
    meta=folder/'kernel-metadata.json'
    info=load(meta)
    old=folder/info['code_file']
    book=load(old)
    compact(book)
    slug='so101-rpl-'+job
    info.update(id='geekdele/'+slug,title='SO101 RPL '+job.title(),code_file=slug+'.ipynb',model_sources=YOLO)
    info['kernel_sources']=[x for x in info['kernel_sources'] if '4367-offline' not in x]
    assert info['is_private'] and not info['enable_gpu'] and not info['enable_internet']
    book['cells'][0]['source']='# ICROS 2027 · Whole 5×5 · '+job+'\n동결한 40개 사후 재검증과 40개 신규 배치의 대응 비교. 매 관측 시 새로 추론한다.'
    save(meta,info)
    (folder/info['code_file']).write_text(json.dumps(book,ensure_ascii=False,separators=(',',':')))
    old.unlink()


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze()
    else:
        build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
