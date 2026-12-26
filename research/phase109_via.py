"""Paired replay with the same registered cylinder and crop. Original HOME timing and priority."""
from pathlib import Path
from unittest.mock import patch
import json
import multiprocessing as mp
import platform
import numpy as np
import scipy
import torch

import phase109_focus as focus
from phase109_shell import RoundReturn
from phase109_evidence import mounts, proof, read, save, table


def worker(jobs):
    with patch.object(focus.experiment, 'ShortReturn', RoundReturn):
        return focus.worker(jobs)


if __name__=='__main__':
    torch.set_num_threads(1)
    pins, roots = mounts()
    proof(pins, roots['zo-proof'])
    refs = [r for r in read(roots['zo-proof']/'trials.csv') if r['track'] in pins['tracks']]
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    assert len(refs)==7
    jobs = [(items[r['seed']], 'both', r) for r in refs]
    save('setup.json', dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
          torch=str(torch.__version__), mujoco='3.3.7', hz=30, substeps=20, horizon=900, home='waypoint_then_rrt',
          source={f.name:focus.experiment.old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker, [jobs[i::3] for i in range(3)]), [])
    for key in records[0]:
        table(key+'.csv', [x for result in records for x in result[key]])
