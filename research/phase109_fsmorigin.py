"""Execute Phase 10.2 A exactly. No learned mask or Oracle in this process."""
from pathlib import Path
import json
import multiprocessing as mp
import platform
import cv2
import numpy as np
import torch
from phase10_loop_roll import Trace,run,ledger,rig
from phase109_evidence import mounts,table,save


def worker(items):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ledger.ROOT=Path('/kaggle/temp/episodes')
    result=[]
    with rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        for item in items:
            trace=Trace('A',None)
            with trace.active():
                trial=run.run(args,item,'A')
            row,=trial[0]
            assert row['initial']==item['initial'] and int(row['steps'])<=18000
            tape=trace.agent.tape
            audit=tape.audit.rows
            seated=len(audit)>=60 and all(x['seated'] for x in audit[-60:])
            home=len(audit)>=15 and all(x['home'] for x in audit[-15:])
            assert trace.net is None and all(r['source']=='depth' for r,_ in trace.samples)
            row.update(seated60=int(seated),home15=int(home),peak_load_n=max(tape.phys['load'],default=0.),
                       recovered=int(seated and home and row['home'] and row['verified'] and row['strict_complete']))
            result.append(dict(trials=trial[0],stages=trial[1],receipts=trial[-1]))
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    cfg=json.loads(Path('fixtures.json').read_bytes())
    pins,_=mounts()
    items=cfg['items']
    assert len(items)==60 and cfg['job']=='fsmorigin'
    save('setup.json',dict(python=platform.python_version(),torch=str(torch.__version__),
         numpy=np.__version__,opencv=cv2.__version__,mujoco='3.3.7',hz=30,substeps=20,deadline=30,
         source={p.name:ledger.filehash(p) for p in Path.cwd().glob('phase*.py')},
         fixtures=ledger.filehash(Path('fixtures.json'))))
    with mp.get_context('spawn').Pool(3) as pool:
        all_rows=sum(pool.map(worker,[items[i::3] for i in range(3)]),[])
    for name in all_rows[0]:
        table(name+'.csv',[x for example in all_rows for x in example[name]])
