"""Verify private CPU runs and import only numeric results with their provenance."""
from pathlib import Path
import sys
import shutil
from unittest.mock import patch
from phase109_book import PRECHECK,digest
from phase109_solorecord import inputs
from phase109_prealloc import OUT,read,save
import phase109_recovery_score as original

JOBS = ('prebase',*PRECHECK)
PROBES = ('restored.csv','probes.csv')


def collect(scratch,job):
    assert job in JOBS
    meta,down = inputs(job,1,scratch)
    with patch.object(original,'OUT',OUT):
        entry = original.import_run(scratch,job,1)
    folder = OUT/job
    if job in PRECHECK:
        for name in PROBES:
            assert name in (down/'files').read_text()
            shutil.copyfile(down/name,folder/name)
            entry['metrics'][name] = digest(folder/name)
    save(folder/'run.json',entry)
    data = read(folder/'trials.csv')
    print(meta['id'],len(data),'home',sum(int(x['recovered']) for x in data),
          'arrived',sum(int(x['transfer'] or 0) for x in data))


if __name__=='__main__':
    for name in sys.argv[2:] or JOBS:
        collect(Path(sys.argv[1]),name)
