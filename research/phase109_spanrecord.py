"""Check sent/pulled code, privacy, source pins, sensor receipts and numerical outputs."""
from pathlib import Path
import sys
from unittest.mock import patch

from phase109_book import SPAN_RUNS
from phase109_spanalloc import OUT
import phase109_twinrecord as prior

TASKS = (*SPAN_RUNS,'spanbase','spancover')
PROBES = ('spanprobe','spanhide')


def collect(scratch,job):
    if job in PROBES:
        prior.boundary(scratch,job,OUT)
        print(job,len(prior.base.read(OUT/job/'boundary.csv')))
    else:
        with patch.multiple(prior,OUT=OUT,JOBS=TASKS):
            prior.collect(scratch,job)


if __name__=='__main__':
    for job in sys.argv[2:] or (*TASKS,*PROBES):
        collect(Path(sys.argv[1]),job)
