"""Calculate the sensor and tracking allowances without reading any success outcomes."""
from hashlib import sha256
from pathlib import Path
from math import ceil
import base64
import json
import re
import shutil
import sys
import numpy as np

from phase109_book import contact_parents,bundle,measured_parents,SOURCES,GAP_DEV,GAP_TEST,GAP_JOBS
from phase109_pairset import ROOT,read,digest
from phase109_viewalloc import fixture
from phase109_recovery_score import save,write

OUT=ROOT/'results/phase10-clearance-v1'
PAIR=ROOT/'results/phase10-paired-v1'
RAW=('setup.json','mounts.json','trials.csv','sensing.csv','options.csv','stages.csv',
     'returns.csv','receipts.csv','audit.csv')


def collect(scratch,job):
    assert job in (*GAP_JOBS,'panlogs','pancamera','gapcontact')
    folder=scratch/(job+'-v1')
    sent=scratch/job
    pull=scratch/('pull-'+job)
    a,b=[json.loads((p/'kernel-metadata.json').read_bytes()) for p in (sent,pull)]
    assert a['id']=='geekdele/so101-phase109-'+job
    assert (a['id']+'/1 has status "KernelWorkerStatus.COMPLETE"') in (folder/'status').read_text()
    assert a['is_private'] and not any(a[k] for k in ('enable_internet','enable_gpu','enable_tpu'))
    assert all(a[k]==b[k] for k in ('id','docker_image','enable_gpu','enable_tpu','enable_internet','is_private'))
    parents=contact_parents() if job=='gapcontact' else measured_parents()
    inputs=([r['source'] for r in parents.values()] if job in ('panlogs','pancamera','gapcontact') else
            [f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()])
    assert a['kernel_sources']==inputs
    assert sorted(b['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in inputs)

    def code(p):
        nb=json.loads((p/a['code_file']).read_bytes())
        return [''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
    assert code(sent)==code(pull)
    raw=base64.b64decode(re.search(r"b64decode\('([^']+)'\)",code(pull)[0])[1])
    assert raw==bundle(job)
    dest=OUT/job
    dest.mkdir(exist_ok=True,parents=True)
    names=RAW
    if job in ('panlogs','pancamera','gapcontact'):
        names=('inputs.json','tracking.csv','pixels.csv')
        if job=='gapcontact':
            names=('inputs.json','contact.csv')
        if job=='pancamera':
            names=('inputs.json','coverage.csv','front.csv')
            for name,data in parents.items():
                group='cross' if name=='crossbase' else 'span'
                data['files']['stages.csv']=digest(ROOT/f'results/phase10-{group}-v1'/name/'stages.csv')
        assert json.loads((folder/'inputs.json').read_bytes())==parents
    else:
        assert digest(folder/'mounts.json')==digest(PAIR/'fsmorigin/mounts.json')
    for name in names:
        assert name in (folder/'files').read_text()
        shutil.copyfile(folder/name,dest/name)
    save(dest/'run.json',dict(id=a['id'],version=1,device='CPU',private=True,internet=False,
         docker=a['docker_image'],status='COMPLETE',inputs=inputs,bundle=sha256(raw).hexdigest(),
         metrics={name:digest(dest/name) for name in names}))


def calibration():
    obsfile=ROOT/'results/phase10-first-v1/errors.csv'
    trackfile=OUT/'panlogs/tracking.csv'
    errors=read(obsfile)
    tracks=read(trackfile)
    assert len(tracks)==len({r['seed'] for r in tracks})==120
    parents=measured_parents()
    for k,v in parents.items():
        receipts=ROOT/'results'/('phase10-cross-v1' if k=='crossbase' else 'phase10-span-v1')/k/'receipts.csv'
        assert digest(receipts)==v['files']['receipts.csv']
        records={r['payload']:int(r['samples']) for r in read(receipts)}
        for r in (x for x in tracks if x['job']==k):
            assert records.pop(r['payload'])==int(r['samples'])
            assert int(r['seed']) in v[r['part']]
        assert not records
    assert not {r['seed'] for r in tracks}&{r['seed'] for r in errors}
    q=[]
    def measure(part,key,rows,n):
        arr=np.array([float(r[key]) for r in rows if r[key]!=''])
        assert np.isfinite(arr).all() and len(arr)>0
        q.append(dict(part=part,metric=key,n=n,known=len(arr),missing=n-len(arr),
                      p50=np.percentile(arr,50),p95=np.percentile(arr,95),maximum=arr.max()))
        return arr.max()

    for part in ('measure','check'):
        rows=[r for r in errors if r['part']==part]
        assert len(rows)==150
        for r in rows:
            if r['outside_mm']:
                assert abs(float(r['center_mm'])-float(r['radial_mm'])-float(r['outside_mm']))<1e-8
        for k in ('center_mm','abs_radial_mm','prior_outside_mm'):
            measure(part,k,rows,len(rows))
        err=measure(part,'outside_mm',rows,len(rows))
        if part=='measure':
            sensor=max(4,ceil(err))
        assert err<=sensor
    assert sensor==4
    train=[r for r in tracks if r['part']=='calibration']
    assert len(train)==60
    for r in train:
        if r['peak_mm']:
            upper=2*np.hypot(50.,20.)*np.sin(float(r['peak_rad'])/2)
            assert abs(float(r['peak_mm'])-upper)<1e-9
        else:
            assert r['samples']=='0'
    peak=measure('calibration','peak_mm',train,60)
    extra=ceil(peak)
    assert 0<extra<12
    config=dict(observation_mm=sensor,extra_mm=extra,nominal_mm=105+8+2+sensor+extra,
                samples=sum(int(x['samples']) for x in train),design=digest(OUT/'design.json'),
                observations=digest(obsfile),tracking=digest(trackfile),controller=digest(ROOT/'research/phase109_gaprun.py'))
    return config,q


def specs():
    cfg,_=calibration()
    dev=[{k:v for k,v in r.items() if k!='initial'} for r in json.loads((PAIR/'fsmorigin.json').read_bytes())['items']]
    test=[fixture(s) for s in range(6211000,6211120,2)]
    assert len(dev)==len(test)==60
    for key in ('scene','seed'):
        assert len({r[key] for r in dev+test})==120
        prior={v[key] for f in (ROOT/'results').glob('phase10-*/fixtures.json')
               for part in json.loads(f.read_bytes()).values() if isinstance(part,list)
               for v in part if isinstance(v,dict) and key in v}
        assert not prior&{v[key] for v in test}
    for batch,items,policy in [(GAP_DEV,dev,'candidate'),(GAP_TEST[:2],test,'baseline'),(GAP_TEST[2:],test,'candidate')]:
        for j,name in enumerate(batch):
            yield name,dict(job=name,policy=policy,extra_mm=12 if policy=='baseline' else cfg['extra_mm'],
                            items=items[j::len(batch)])


if __name__=='__main__':
    for job in sys.argv[2:]:
        collect(Path(sys.argv[1]),job)
    if len(sys.argv)==1 or 'panlogs' in sys.argv[2:]:
        config,quantiles=calibration()
        print(config,*quantiles,sep='\n')
        save(OUT/'freeze.json',config)
        write(OUT/'quantiles.csv',quantiles)
        for name,cfg in specs():
            save(OUT/(name+'.json'),cfg)
