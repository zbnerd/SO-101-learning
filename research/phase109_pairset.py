"""Rebuild only the development cohort. Labels and outcomes stay out of the run input."""
import csv
import json
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from phase09_payload_protocol import old,fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase10-paired-v1'
JOBS=('fsmorigin','truthone','truthtwo')


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def reference():
    cross=ROOT/'results/phase10-cross-v1'
    paired={r['seed']:r for r in read(cross/'paired.csv') if r['group']=='random'}
    assert len(paired)==60
    cache={}
    for step,start in zip(('roi','glimpse','twin','span','cross'),(6071000,6091000,6121000,6141000,6161000)):
        cfg=json.loads((ROOT/f'results/phase10-{step}-v1/fixtures.json').read_bytes())
        assert [r['seed'] for r in cfg['random']]==list(range(start,start+24,2))
        for item in cfg['random']:
            s=item['seed']
            ref=paired.pop(str(s))
            name=ref['source']
            d=(cross if name=='crossbase' else ROOT/'results/phase10-span-v1')/name
            if name not in cache:
                metadata=json.loads((d/'run.json').read_bytes())
                assert all(digest(d/k)==v for k,v in metadata['metrics'].items())
                cache[name]={r['seed']:r for r in read(d/'trials.csv')}
            row=cache[name][str(s)]
            with patch.dict(old.START,both=s):
                scene=old.layout('both',s)
            assert item['group']==row['group']=='both' and row['shape']=='round_bin'
            assert fingerprint(scene)==item['scene']==row['scene']
            assert all(int(row[k] or 0)==int(ref['clean_'+k]) for k in
                       ('selected','plan','hold','transfer','home','seated60','home15','complete','recovered'))
            yield dict(item,initial=row['initial']),name,row,ref
    assert not paired


def cohort(job):
    items=[r[0] for r in reference()]
    assert all(len({r[k] for r in items})==60 for k in ('scene','seed','initial'))
    if job!='fsmorigin':
        items=items[JOBS.index(job)-1::2]
    return dict(job=job,items=items)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for job in JOBS:
        (OUT/(job+'.json')).write_text(json.dumps(cohort(job),indent=2)+'\n')
