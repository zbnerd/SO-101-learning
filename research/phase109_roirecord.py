"""Import only numerical results after verifying pinned CPU notebook inputs and code."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from unittest.mock import patch
from phase109_book import ROI_REPLAY,roi_parent,bundle,digest,ROOT
from phase109_roialloc import OUT,read,save
from phase109_prealloc import OUT as PRIOR
from phase109_solorecord import inputs
import phase109_recovery_score as original

JOBS = ('roibase','roinew',*ROI_REPLAY)
FILES = ('mounts.json','probe.json','restored.csv','cases.csv','views.csv','times.csv')


def replay(scratch,job):
    meta,path = inputs(job,1,scratch)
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
    assert digest(path/'mounts.json')==digest(PRIOR/'preold/mounts.json')
    info = json.loads((path/'probe.json').read_bytes())
    for k,h in info['source'].items():
        assert digest(ROOT/'research'/k)==h
    assert tuple(info['parents'])==ROI_REPLAY[job]
    for parent,files in info['parents'].items():
        assert 'geekdele/so101-phase109-'+parent+'/1' in meta['kernel_sources']
        folder = roi_parent(parent)
        for k,h in files.items():
            assert digest(folder/k)==h
    dest = OUT/job
    dest.mkdir(exist_ok=True)
    metrics = {}
    for k in FILES:
        assert k in (path/'files').read_text()
        shutil.copyfile(path/k,dest/k)
        metrics[k] = digest(dest/k)
    return dict(id=meta['id'],version=1,status='COMPLETE',private=True,device='CPU',internet=False,
                inputs=meta['kernel_sources'],docker=meta['docker_image'],
                bundle=sha256(blob).hexdigest(),metrics=metrics)


def collect(scratch,job):
    assert job in JOBS
    inputs(job,1,scratch)
    if job in ROI_REPLAY:
        result = replay(scratch,job)
        data = read(OUT/job/'cases.csv')
        print(job,'poses',len(read(OUT/job/'restored.csv')),'rows',len(data),
              'occupied',[(k,sum(int(r[k]) for r in data if r['subset']!='empty'))
                        for k in ('combined','full','roi','tile')])
    else:
        with patch.object(original,'OUT',OUT):
            result = original.import_run(scratch,job,1)
        rows = read(OUT/job/'trials.csv')
        print(job,len(rows),'transfer',sum(int(x['transfer'] or 0) for x in rows),
              'strict',sum(int(x['recovered']) for x in rows))
    save(OUT/job/'run.json',result)


if __name__=='__main__':
    for job in sys.argv[2:] or JOBS:
        collect(Path(sys.argv[1]),job)
