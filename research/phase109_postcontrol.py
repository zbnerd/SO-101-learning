"""Follow-up ablation on the five prior recoveries only. No pilot or protected cases."""
from pathlib import Path
import json
import multiprocessing as mp
import platform

import numpy as np
import scipy
import torch

from phase109_posture import SPEC, worker, old
from phase109_evidence import mounts, proof, read, save, table

MODES = ('x-stock-normal','y-stock-normal','all-stock-raised')


if __name__=='__main__':
    torch.set_num_threads(1)
    pins,roots = mounts()
    proof(pins,roots['zo-proof'])
    refs = [r for r in read(roots['zo-proof']/'trials.csv')
            if r['track'] in pins['tracks'] and int(r['seed']) not in SPEC['blocked']]
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    jobs = [(items[r['seed']],r,mode) for r in refs for mode in MODES]
    assert len(jobs)==15
    save('setup.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
         torch=str(torch.__version__),mujoco='3.3.7',hz=30,substeps=20,horizon=900,
         protocol=old.ledger.filehash(Path('posture.json')),cases=[[j['seed'],m] for j,_,m in jobs],
         source={f.name:old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    assert len(records)==len(jobs)
    for key in records[0]:
        table(key+'.csv',[x for result in records for x in result[key]])
