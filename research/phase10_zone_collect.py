"""Validate source, private remote inventory and immutable Kaggle scalar receipts."""
from collections import Counter,defaultdict
from pathlib import Path
from shutil import copyfile
import sys
from phase09_adapt_archive import source
from phase10_aff_collect import rows
from phase10_zone_cpu import OUT, PRIOR, digest, load, save


def check(work,job,files):
    root=work/(job+'out')
    rt=load(root/'runtime.json')
    assert rt['job']==job
    assert rt['spec']==digest(work/('config-'+job)/'allocation.json')
    planned=load(OUT/(job+'.json'))['jobs'][job]
    ids={str(r['seed']):r for r in planned}
    scenes=rows(root/'scenes.csv')
    assert len(scenes)==len(ids)==len(planned)
    assert {r['seed'] for r in scenes}==set(ids)
    groups=defaultdict(list)
    seen=set()
    for r in rows(root/'choices.csv'):
        key=(r['seed'],r['action'],r['mode'])
        assert key not in seen and r['split']==ids[r['seed']]['split']
        seen.add(key)
        groups[r['seed']].append(r)
        if int(r['issued']):
            assert r['gate']=='clear' and r['supervisor']=='dry_pass' and int(r['steps'])>0
            assert r['split'] not in ('posthoc','archive','diagnostic')
            assert f"turn-{r['seed']}-{r['action']}.npz" in files
        else:
            assert not r['success']
    masks=rows(root/'maps.csv')
    assert Counter(r['seed'] for r in masks)==Counter({s:4 for s in ids})
    for r in scenes:
        s=r['seed']
        assert r['scene']==ids[s]['scene'] and r['split']==ids[s]['split']
        assert all('zone/'+s+'/'+k in files for k in ('teacher.npz','sensor.npz','checkpoint.json'))
        assert sum(int(q['issued']) for q in groups[s])==int(r['issued'])
        n=4 if r['split'] in ('archive','posthoc','diagnostic') else 8
        assert sum(q['mode']=='original' for q in groups[s])==n
    if job=='zo-probe':
        ref={(r['seed'],r['action']):r['preview'] for r in rows(PRIOR/'aff-turn/turns.csv')}
        now={(s,r['action']):r['gate'] for s,batch in groups.items() for r in batch
             if r['split']=='archive' and r['mode']=='original'}
        assert now==ref
    print(job,len(scenes),sum(int(r['size']) for r in scenes),rt['wall'])


def collect(work,job,v):
    meta,cells=source(work/job)
    saved,online=source(work/(job+'src'))
    assert meta['id']==saved['id']=='geekdele/so101-rpl-'+job and cells==online
    for a in meta,saved:
        assert a['is_private'] and not any(a[k] for k in ('enable_gpu','enable_tpu','enable_internet'))
    assert sorted(x.split('/')[1] for x in meta['kernel_sources'])==sorted(x.split('/')[1] for x in saved['kernel_sources'])
    src=work/(job+'out')
    inventory=(src/'files.txt').read_text().splitlines()
    files=set(inventory)
    assert len(files)==len(inventory) and 'runtime.json' in files
    if 'scenes.csv' in files:
        check(work,job,files)
    keep=['runtime.json']+sorted(f for f in files if '/' not in f and f.endswith('.csv') and not f.startswith('progress'))
    out=OUT/job
    out.mkdir(exist_ok=True,parents=True)
    for f in keep:
        if (out/f).exists():
            assert digest(out/f)==digest(src/f)
        else:
            copyfile(src/f,out/f)
    save(out/'run.json',dict(id=meta['id'],private=True,version=v,device='CPU',
        docker=saved.get('docker_image'),inputs=meta['kernel_sources'],outputs=sorted(files),
        source=digest(work/job/meta['code_file']),sha256={f:digest(out/f) for f in keep}))


if __name__=='__main__':
    collect(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
