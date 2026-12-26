"""Collect versioned numerical ledgers only, validating the submitted and returned code."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from unittest.mock import patch
from phase109_book import bundle,OCC,digest,ROOT
import phase109_recovery_score as original
from phase109_soloalloc import OUT
from phase109_recovery_score import read,save

JOBS = ('solopair','soloprev','soloold','solonew','solobank')
EXTRA = ('mounts.json','probe.json','restored.csv','obstacles.csv')


def inputs(job,number,scratch):
    meta = json.loads((scratch/job/'kernel-metadata.json').read_bytes())
    path = scratch/f'{job}-v{number}'
    assert meta['id']=='geekdele/so101-phase109-'+job
    assert meta['id']+'/'+str(number)+' has status "KernelWorkerStatus.COMPLETE"' in (path/'status').read_text()
    return meta,path


def import_obstacles(job,version,scratch):
    assert version==2, 'Exclude the unverified v1 depth renderer'
    meta,path = inputs(job,version,scratch)
    back = scratch/('pull-'+job)
    actual = json.loads((back/'kernel-metadata.json').read_bytes())
    for k in ('id','is_private','enable_gpu','enable_tpu','enable_internet','docker_image'):
        assert meta[k]==actual[k]
    assert meta['is_private'] and not any(meta[k] for k in ('enable_gpu','enable_tpu','enable_internet'))
    assert sorted(actual['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in meta['kernel_sources'])
    def code(d):
        return [''.join(c['source']).strip() for c in json.loads((d/meta['code_file']).read_bytes())['cells']
                if c['cell_type']=='code']
    assert code(scratch/job)==code(back)
    blob = base64.b64decode(re.search(r"b64decode\('([^']+)'\)",code(back)[0])[1])
    assert blob==bundle(job)
    assert digest(path/'mounts.json')==digest(OUT/OCC[job]/'mounts.json')
    desc = json.loads((path/'probe.json').read_bytes())
    for k,h in desc['source'].items():
        assert digest(ROOT/'research'/k)==h
    assert desc['parent']['source']==OCC[job] and desc['parent']['version']==1
    for k,h in desc['parent']['files'].items():
        assert digest(OUT/OCC[job]/k)==h
    metrics = {}
    dest = OUT/job
    dest.mkdir(exist_ok=True)
    for k in EXTRA:
        assert k in (path/'files').read_text()
        shutil.copyfile(path/k,dest/k)
        metrics[k] = digest(dest/k)
    return dict(id=meta['id'],version=version,status='COMPLETE',private=True,device='CPU',
                internet=False,inputs=meta['kernel_sources'],docker=meta['docker_image'],
                bundle=sha256(blob).hexdigest(),metrics=metrics)


def rejected(scratch):
    """Keep the first, invalid render attempt identifiable without scoring it."""
    ledger = []
    for job in OCC:
        meta,path = inputs(job,1,scratch)
        assert meta['is_private'] and not meta['enable_gpu']
        prior = json.loads((path/'probe.json').read_bytes())
        assert prior['parent']['source']==OCC[job]
        data = read(path/'obstacles.csv')
        center = [r for r in data if (r['x_mm'],r['y_mm'],r['width'])==('0','0','28')]
        assert len(center)==len(prior['cases']) and len(data)==len(center)*84
        ledger.append(dict(id=meta['id'],version=1,status='COMPLETE',scored=False,
            reason='uninitialized segid, no per-pixel depth composition check',
            images_source=prior['source']['phase109_soloobstacle.py'],
            output_sha256={k:digest(path/k) for k in EXTRA},
            poses=len(center),zero_pixel_center28=[x['seed'] for x in center if x['base_px']=='0']))
    save(OUT/'excluded.json',ledger)


def collect(scratch,job,version=1):
    inputs(job,version,scratch)
    if job in JOBS:
        with patch.object(original,'OUT',OUT):
            entry = original.import_run(scratch,job,version)
        rows = read(OUT/job/'trials.csv')
        trace = read(OUT/job/'sensing.csv')
        print(job,len(rows),'complete',sum(int(r['recovered']) for r in rows),
              'arrival',sum(int(r['transfer'] or 0) for r in rows),
              'priors',sum(r['kind']=='floor_prior' for r in trace))
    else:
        entry = import_obstacles(job,version,scratch)
        print(job,'replayed',len(read(OUT/job/'restored.csv')))
    save(OUT/job/'run.json',entry)


if __name__=='__main__':
    for job in sys.argv[2:]:
        if job=='excluded':
            rejected(Path(sys.argv[1]))
            continue
        name,_,v = job.partition('/')
        collect(Path(sys.argv[1]),name,int(v or 1))
