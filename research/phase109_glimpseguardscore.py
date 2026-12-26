"""Verify archived pre-dispatch checks separately from the 56 paired task scores."""
import base64
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import sys
from zipfile import ZipFile
from phase109_book import bundle,digest,ROOT
from phase109_glimpsealloc import OUT,read,save
from phase109_solorecord import inputs

JOB = 'glimpseshield'
FILES = ('setup.json','mounts.json','proof.json','offsets.csv','boundary.csv')


def collect(scratch,job=JOB,output=OUT):
    meta,src = inputs(job,1,scratch)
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
    for name in ('proof.json','mounts.json','offsets.csv'):
        assert digest(src/name)==digest(OUT/'glimpsebase'/name)
    dest = output/job
    dest.mkdir(exist_ok=True)
    metrics = {}
    for name in FILES:
        assert name in (src/'files').read_text()
        shutil.copyfile(src/name,dest/name)
        metrics[name] = digest(dest/name)
    save(dest/'run.json',dict(id=meta['id'],version=1,status='COMPLETE',private=True,internet=False,
         device='CPU',docker=meta['docker_image'],inputs=meta['kernel_sources'],
         bundle=sha256(blob).hexdigest(),metrics=metrics))


def verify():
    folder = OUT/JOB
    meta = json.loads((folder/'run.json').read_bytes())
    assert meta['private'] and not meta['internet'] and meta['device']=='CPU' and meta['version']==1
    blob = bundle(JOB)
    assert sha256(blob).hexdigest()==meta['bundle']
    cfg = json.loads((folder/'setup.json').read_bytes())
    with ZipFile(io.BytesIO(blob)) as z:
        assert sha256(z.read('fixtures.json')).hexdigest()==cfg['fixtures']
    for k,h in cfg['source'].items():
        assert digest(ROOT/'research'/k)==h
    for k in FILES:
        assert digest(folder/k)==meta['metrics'][k]
    active = read(folder/'boundary.csv')
    assert len(active)==172 and all(x['steps']=='0' for x in active)
    def key(r):
        return (r['seed'],r['case'])
    before = {key(r):r for r in active if r['controller']!='Shield'}
    after = {key(r):r for r in active if r['controller']=='Shield'}
    assert len(before)==86 and before.keys()==after.keys()
    initial = {key(r):r for r in read(OUT/'glimpsefix/boundary.csv') if r['case']!='present'}
    assert len(initial)==30
    assert {s for s,c in before if c=='present'}=={r['seed'] for r in read(OUT/'paired.csv')}
    assert all(before[k]['controller']=='Region' for k in initial)
    def targets(rows):
        return [s+'_'+c for s,c in sorted(initial) if int(rows[s,c]['target'])]
    changes = [s for s,c in before if c=='present' and before[s,c]['reason']!=after[s,c]['reason']]
    return dict(baseline=targets(before),reviewed=targets(initial),veto=targets(after),
                changed=changes,negative=Counter(after[k]['reason'] for k in initial),
                positive=Counter(v['reason'] for k,v in after.items() if k not in initial))


if __name__=='__main__':
    if len(sys.argv)>1:
        collect(Path(sys.argv[1]))
    print(verify())
