"""Import only numerical metrics after checking v1 private CPU builds and original inputs."""
from pathlib import Path
import sys
from unittest.mock import patch
import phase109_recovery_score as base
from phase109_glimpseguardscore import collect as boundary, inputs
from phase109_book import TWIN_RUNS
from phase109_twinalloc import OUT

JOBS = ('twinbase','twincover',*TWIN_RUNS)


def collect(scratch,job):
    if job=='twinprobe':
        boundary(scratch,job,OUT)
        print(job,len(base.read(OUT/job/'boundary.csv')))
        return
    assert job in JOBS
    inputs(job,1,scratch)
    with patch.object(base,'OUT',OUT):
        data = base.import_run(scratch,job,1)
    base.save(OUT/job/'run.json',data)
    rows = base.read(OUT/job/'trials.csv')
    print(job,len(rows),'strict',sum(int(r['recovered']) for r in rows))


if __name__=='__main__':
    for job in sys.argv[2:] or (*JOBS,'twinprobe'):
        collect(Path(sys.argv[1]),job)
