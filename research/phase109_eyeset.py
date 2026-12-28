"""Bind the offline audit and the simulator integration check to verified source bundles."""
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from zipfile import ZipFile
from io import BytesIO
from phase109_book import bundle,eye_parents,SOURCES
from phase109_gapset import OUT as PREV,ROOT,RAW,read,write,save,digest

OUT=ROOT/'results/phase10-observation-audit-v1'
SMOKE=dict(start=6241000,count=3)
FILES={'eyeprobe':('inputs.json','frames.csv','rim.csv','association.csv','front.csv'),
       'sim':(*RAW,'draws.csv','fixtures.json')}


def inputs(job):
    if job=='eyeprobe':
        return [v['source'] for v in eye_parents().values()]
    return [f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()]


def payload(job):
    return bundle(job,SMOKE if job=='sim' else None)


def verify(job):
    dest=OUT/job
    meta=json.loads((dest/'run.json').read_bytes())
    assert meta['id']=='geekdele/so101-phase109-'+job and meta['version']==1
    assert meta['private'] and not meta['internet'] and meta['device']=='CPU'
    assert meta['inputs']==inputs(job) and meta['status']=='COMPLETE'
    assert meta['metrics']=={f:digest(dest/f) for f in FILES[job]}
    source=payload(job)
    assert meta['bundle']==sha256(source).hexdigest()
    if job=='eyeprobe':
        parents=eye_parents()
        for k,spec in parents.items():
            assert all(digest(PREV/k/f)==h for f,h in spec['files'].items())
        assert json.loads((dest/'inputs.json').read_bytes())==parents
        assert sorted({int(r['seed']) for r in read(dest/'frames.csv')})==sorted(
            v for d in parents.values() for v in d['seeds'])
    else:
        assert digest(dest/'mounts.json')==digest(PREV/'gapdeva/mounts.json')
        cfg=json.loads((dest/'fixtures.json').read_bytes())
        setup=json.loads((dest/'setup.json').read_bytes())
        with ZipFile(BytesIO(source)) as z:
            assert setup['source']=={k:sha256(z.read(k)).hexdigest() for k in z.namelist() if k.endswith('.py')}
            assert setup['fixtures']==sha256(z.read('request.json')).hexdigest()
        assert cfg['nominal_mm']==122 and cfg['request']==SMOKE
        draws=read(dest/'draws.csv')
        accepted={r['seed']:r for r in draws if int(r['accepted'])}
        assert len(accepted)==len(cfg['items'])==SMOKE['count']
        trials=read(dest/'trials.csv')
        assert len(trials)==len(accepted)==len({r['seed'] for r in trials})
        for r in trials:
            check=accepted[r['seed']]
            assert r['initial']==check['initial'] and r['scene']==check['scene']
            assert not int(check['contacts'])
        required=[float(r['required_mm']) for r in read(dest/'sensing.csv') if r['kind']=='first' and r['required_mm']]
        assert required and min(required)>=122-1e-8
    return meta


def collect(scratch,job):
    folder=scratch/(job+'-v1')
    sent=scratch/job
    pull=scratch/('pull-'+job)
    a,b=[json.loads((p/'kernel-metadata.json').read_bytes()) for p in (sent,pull)]
    assert a['id']=='geekdele/so101-phase109-'+job
    assert (a['id']+'/1 has status "KernelWorkerStatus.COMPLETE"') in (folder/'status').read_text()
    assert a['is_private'] and not any(a[k] for k in ('enable_internet','enable_gpu','enable_tpu'))
    assert all(a[k]==b[k] for k in ('id','docker_image','enable_gpu','enable_tpu','enable_internet','is_private'))
    assert a['kernel_sources']==inputs(job)
    assert sorted(b['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in inputs(job))

    def code(p):
        nb=json.loads((p/a['code_file']).read_bytes())
        return [''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
    assert code(sent)==code(pull)
    raw=b64decode(re.search(r"b64decode\('([^']+)'\)",code(pull)[0])[1])
    assert raw==payload(job)
    dest=OUT/job
    dest.mkdir(exist_ok=True,parents=True)
    for f in FILES[job]:
        assert f in (folder/'files').read_text()
        shutil.copyfile(folder/f,dest/f)
    save(dest/'run.json',dict(id=a['id'],version=1,device='CPU',private=True,internet=False,
         docker=a['docker_image'],status='COMPLETE',inputs=inputs(job),bundle=sha256(raw).hexdigest(),
         metrics={name:digest(dest/name) for name in FILES[job]}))
    verify(job)


if __name__=='__main__':
    for task in sys.argv[2:]:
        collect(Path(sys.argv[1]),task)
    if len(sys.argv)==1:
        for task in FILES:
            verify(task)
