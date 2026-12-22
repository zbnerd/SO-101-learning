"""Versioned CLI outputs only. Do not download camera/state archives or model weights."""
import csv
from pathlib import Path
from shutil import copyfile
import sys
from phase09_adapt_archive import source
from phase10_aff_cpu import OUT, digest, load, save


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(work, job, version):
    meta, cells=source(work/job)
    saved, online=source(work/(job+'src'))
    assert meta['id']==saved['id']=='geekdele/so101-rpl-'+job and cells==online
    for info in (meta,saved):
        assert info['is_private'] and not any(info[k] for k in ('enable_gpu','enable_internet','enable_tpu'))
    assert sorted(x.split('/')[1] for x in meta['kernel_sources'])==sorted(x.split('/')[1] for x in saved['kernel_sources'])
    src=work/(job+'out')
    files=set((src/'files.txt').read_text().splitlines())
    rt=load(src/'runtime.json')
    keep=['runtime.json']
    if job=='aff-pilot':
        keep+=['forecast.csv','quality.csv','selection.csv']
        assert rt['verified'] and set(rt['weights'])<=files
        assert len(rows(src/'forecast.csv'))==13*4*24
        assert all(digest(src/f)==digest(work/'err1'/f) for f in keep[1:])
        save(OUT/'pilot-repair.json',dict(version=1,excluded=True,reason="KeyError warnings after scoring",
             fix="read metrics.meta.warnings", corrected=2, identical={f:digest(src/f) for f in keep[1:]}))
    elif job.startswith(('aff-probe','aff-data','aff-hard','aff-test')):
        spec=OUT/('freeze.json' if job.startswith('aff-test') else 'allocation.json')
        plan=load(spec)['jobs'][job]
        assert rt['spec']==digest(spec) and abs(rt['dt']-1/600)<5e-9
        if job.startswith('aff-test'):
            keep.append('live.csv')
            assert rt['weight']==load(spec)['weight'] and len(rows(src/'live.csv'))==len(plan)
        keep+=['receipts.csv','actions.csv','previews.csv']
        actions=rows(src/'actions.csv')
        ids={str(r['seed']):r for r in plan}
        assert len(actions)==9*len(ids) and len(rows(src/'previews.csv'))==4*len(ids)
        receipts=rows(src/'receipts.csv')
        assert len(receipts)==len(ids) and {r['seed'] for r in receipts}==set(ids)
        for s,row in ids.items():
            batch=[r for r in actions if r['seed']==s]
            assert {x['action'] for x in batch}==set(rt['candidates'])
            assert all(len({x[k] for x in batch})==1 for k in ['parent','scene','features','before'])
            assert all(x['scene']==row['scene'] and x['split']==row['split'] and not x['physical_success']
                       and x['issued']=='0' and x['steps']=='0' for x in batch)
            assert {f'branches/{s}/record.npz',f'branches/{s}/receipt.json'}<=files
        if job!='aff-hard':
            keep+=['baseline.csv']
            assert len(rows(src/'baseline.csv'))==len(ids)
        print(len(ids),sum(int(r['size']) for r in receipts),rt['wall'])
    else:
        keep += sorted(f for f in files if '/' not in f and f.endswith('.csv') and not f.startswith('progress'))
    out=OUT/job
    out.mkdir(exist_ok=True,parents=True)
    for f in keep:
        assert f in files
        if (out/f).exists():
            assert digest(out/f)==digest(src/f)
        copyfile(src/f,out/f)
    save(out/'run.json',dict(id=meta['id'],private=True,version=version,device='CPU',
        docker=saved.get('docker_image'),inputs=meta['kernel_sources'],outputs=sorted(files),
        source=digest(work/job/meta['code_file']),sha256={f:digest(out/f) for f in keep}))


if __name__=='__main__':
    collect(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
