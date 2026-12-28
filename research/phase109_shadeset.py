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
from phase109_book import bundle,eye_parents,SOURCES,SHADE_RUNS,SHADE_RETRY
from phase109_gapset import OUT as PREV,ROOT,RAW,read,write,save,digest

OUT=ROOT/'results/phase10-shade-v1'
FILES={'shadeprobe':('inputs.json','pixels.csv'),
       **{j:('mounts.json','boundary.csv','calls.csv') for j in ('shadeguard','shadewide','shadecheck')},
       **{name:RAW for name in (*SHADE_RUNS,'shadetrial')}}


def inputs(job):
    if job=='shadeprobe':
        return [v['source'] for v in eye_parents().values()]
    return [f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()]


REPLACEMENT={old:k for k,old in SHADE_RETRY.items()}
ERROR="TypeError: Shade.confirm() missing 2 required positional arguments: 'b' and 'reason'"


def payload(job):
    return bundle(REPLACEMENT.get(job,job))


def verify_attempt(job):
    item=json.loads((OUT/job/'attempt.json').read_bytes())
    assert item['id']=='geekdele/so101-phase109-'+job and item['version']==1
    assert item['status']=='ERROR' and item['error']==ERROR and item['scored']==0
    original=bundle(job)
    assert item['bundle']==sha256(original).hexdigest()
    with ZipFile(BytesIO(original)) as a,ZipFile(BytesIO(payload(job))) as b:
        assert a.namelist()==b.namelist()
        changed=[k for k in a.namelist() if a.read(k)!=b.read(k)]
        assert 'phase109_shade.py' in changed
        for k in changed:
            assert a.read(k).replace(b'confirm(',b'confirm_views(')==b.read(k)
    return item


def verify(job):
    dest=OUT/job
    meta=json.loads((dest/'run.json').read_bytes())
    assert meta['id']=='geekdele/so101-phase109-'+REPLACEMENT.get(job,job) and meta['version']==1
    if job in REPLACEMENT:
        verify_attempt(job)
    assert meta['private'] and not meta['internet'] and meta['device']=='CPU'
    assert meta['inputs']==inputs(job) and meta['status']=='COMPLETE'
    assert meta['metrics']=={f:digest(dest/f) for f in FILES[job]}
    source=payload(job)
    assert meta['bundle']==sha256(source).hexdigest()
    if job=='shadeprobe':
        parents=eye_parents()
        for k,spec in parents.items():
            assert all(digest(PREV/k/f)==h for f,h in spec['files'].items())
        assert json.loads((dest/'inputs.json').read_bytes())==parents
        assert sorted({int(r['seed']) for r in read(dest/'pixels.csv')})==sorted(
            v for d in parents.values() for v in d['seeds'])
    else:
        assert digest(dest/'mounts.json')==digest(PREV/'gapdeva/mounts.json')
        if job in ('shadeguard','shadewide','shadecheck'):
            return meta
        cfg=json.loads((OUT/(job+'.json')).read_bytes())
        setup=json.loads((dest/'setup.json').read_bytes())
        with ZipFile(BytesIO(source)) as z:
            assert setup['source']=={k:sha256(z.read(k)).hexdigest() for k in z.namelist() if k.endswith('.py')}
            assert setup['fixtures']==sha256(z.read('fixtures.json')).hexdigest()
        assert setup['job']==job and setup['nominal_mm']==122
        assert (setup['mujoco'],setup['hz'],setup['substeps'],setup['deadline'])==('3.3.7',30,20,30)
        accepted={str(r['seed']):r for r in cfg['items']}
        trials=read(dest/'trials.csv')
        assert len(trials)==len(accepted)==len({r['seed'] for r in trials})
        for r in trials:
            check=accepted[r['seed']]
            assert r['initial']==check['initial'] and r['scene']==check['scene']
        required=[float(r['required_mm']) for r in read(dest/'sensing.csv') if r['kind']=='first' and r['required_mm']]
        assert required and min(required)>=122-1e-8
    return meta


def sent_code(scratch,job,status):
    folder=scratch/(job+'-v1')
    sent=scratch/job
    pull=scratch/('pull-'+job)
    a,b=[json.loads((p/'kernel-metadata.json').read_bytes()) for p in (sent,pull)]
    assert a['id']=='geekdele/so101-phase109-'+job
    assert (a['id']+'/1 has status "KernelWorkerStatus.'+status+'"') in (folder/'status').read_text()
    assert a['is_private'] and not any(a[k] for k in ('enable_internet','enable_gpu','enable_tpu'))
    assert all(a[k]==b[k] for k in ('id','docker_image','enable_gpu','enable_tpu','enable_internet','is_private'))
    assert a['kernel_sources']==inputs(job)
    assert sorted(b['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in inputs(job))

    def code(p):
        nb=json.loads((p/a['code_file']).read_bytes())
        return [''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
    assert code(sent)==code(pull)
    raw=b64decode(re.search(r"b64decode\('([^']+)'\)",code(pull)[0])[1])
    assert raw==bundle(job)
    return a,raw,folder


def attempts(scratch,job):
    job=SHADE_RETRY.get(job,job)
    dest=OUT/job
    dest.mkdir(exist_ok=True,parents=True)
    if job in REPLACEMENT:
        a,raw,folder=sent_code(scratch,job,'ERROR')
        log=folder/('so101-phase109-'+job+'.log')
        assert ERROR in log.read_text() and not (folder/'trials.csv').exists()
        assert digest(folder/'mounts.json')==digest(PREV/'gapdeva/mounts.json')
        save(dest/'attempt.json',dict(id=a['id'],version=1,status='ERROR',error=ERROR,
             scored=0,bundle=sha256(raw).hexdigest(),replacement=REPLACEMENT[job],
             log_sha256=digest(log),setup_sha256=digest(folder/'setup.json')))
        verify_attempt(job)


def collect(scratch,job):
    job=SHADE_RETRY.get(job,job)
    attempts(scratch,job)
    dest=OUT/job
    a,raw,folder=sent_code(scratch,REPLACEMENT.get(job,job),'COMPLETE')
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
