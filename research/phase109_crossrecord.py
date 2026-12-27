"""Check sent/pulled code, privacy, source pins, sensor receipts and numerical outputs."""
from pathlib import Path
import sys
import shutil
from unittest.mock import patch

from phase109_book import CROSS_RUNS,CROSS_ORIGINAL,SIDE_BATCHES
from phase109_crossalloc import OUT
import phase109_twinrecord as prior

TASKS = (*CROSS_RUNS,*CROSS_ORIGINAL,*SIDE_BATCHES,'crossbase')
PROBES = ('crossmore','crosshide','sidehide','sidemore')


def collect(scratch,job):
    if job in PROBES:
        prior.boundary(scratch,job,OUT)
        print(job,len(prior.base.read(OUT/job/'boundary.csv')))
    else:
        with patch.multiple(prior,OUT=OUT,JOBS=TASKS):
            prior.collect(scratch,job)
        if job in SIDE_BATCHES:
            _,source = prior.inputs(job,1,scratch)
            assert 'boundary.csv' in (source/'files').read_text()
            dst = OUT/job/'boundary.csv'
            shutil.copyfile(source/'boundary.csv',dst)
            run = dst.with_name('run.json')
            import json
            info = json.loads(run.read_bytes())
            info['metrics'][dst.name] = prior.base.digest(dst)
            prior.base.save(run,info)


if __name__=='__main__':
    for job in sys.argv[2:] or (*TASKS,*PROBES):
        collect(Path(sys.argv[1]),job)
