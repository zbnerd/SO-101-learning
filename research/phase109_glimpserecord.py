"""Import numeric results from verified CPU runs. Predeclare every affected frame-2 branch."""
from pathlib import Path
import sys
from unittest.mock import patch
import shutil
from phase109_glimpsealloc import ROI,OUT,fixture,read,save
from phase109_solorecord import inputs
from phase109_book import digest
import phase109_recovery_score as base

JOBS = ('glimpsebase','glimpseold','glimpsenew','glimpsefix','glimpseplain','glimpsecover')


def registry():
    cases = []
    for root in (ROI/'roinew',OUT/'glimpsebase'):
        logs = read(root/'sensing.csv')
        for row in read(root/'trials.csv'):
            if any(x['original']==row['original'] and x['kind']=='evidence' and
                   x['tick']=='0' and x['frame']=='2' and x['cube']=='uncertain' for x in logs):
                cases.append(fixture(int(row['seed'])))
    controls = [fixture(int(r['seed'])) for r in read(ROI/'roinew/trials.csv')
                if r['reason'].startswith('target_')]
    assert len(controls)==6 and len(cases)==len({r['seed'] for r in cases})
    return dict(uncertain=cases,controls=controls)


def collect(scratch,job):
    assert job in JOBS
    _,path = inputs(job,1,scratch)
    with patch.object(base,'OUT',OUT):
        data = base.import_run(scratch,job,1)
    if job=='glimpsefix':
        assert 'boundary.csv' in (path/'files').read_text()
        f = OUT/job/'boundary.csv'
        shutil.copyfile(path/'boundary.csv',f)
        data['metrics'][f.name] = digest(f)
    save(OUT/job/'run.json',data)
    if job=='glimpsebase':
        save(OUT/'review.json',registry())
    print(job,len(read(OUT/job/'trials.csv')))


if __name__=='__main__':
    for job in sys.argv[2:] or JOBS:
        collect(Path(sys.argv[1]),job)
