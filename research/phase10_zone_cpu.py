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
        assert seeds.isdisjoint(re.findall(rb'(?<![a-zA-Z0-9.])48\d{5}(?![a-zA-Z0-9])',blob)),p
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


def plan(job):
    dest=OUT/(job+'.json')
    if dest.exists():
        return load(dest)
    if job=='zo-probe':
        items=[row(g,4811000+1000*i+j,'pilot') for j in range(4) for i,g in enumerate(JOBS)]
        checked=exclude(items)
        items+=audit()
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
    files=[R/('phase09_'+s+'.py') for s in CORE+['pitch_yblind','pitch_yclear']]
    files+=[R/('phase10_'+s+'.py') for s in extras]
    checks={f.name:digest(f) for f in files+[alloc,R/(program+'.py')]}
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
