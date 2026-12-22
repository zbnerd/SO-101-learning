"""Versioned private CPU task rollouts. Negative controls are non-dispatching."""
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import phase09_pitch_roll as old
import phase09_pitch_xroll as audit
from phase09_pitch_ycontrol import Observer
from phase09_expert import wire,filehash
from phase10_zone_control import Guided

DATA,JOB,h=old.DATA,old.JOB,old.h
NAMES=('trials','events','angles','views','looks','choices','poses','receipts','search','requests')
CASES=(*old.negative.NEG,'thin','touch','missing_target','missing_bin')


def load():
    torch.set_num_threads(1)
    old.ledger.ROOT=Path('/kaggle/temp/episodes')
    if DATA.get('weights'):
        from phase10_zone_search import load_models
        file,=Path('/kaggle/input').rglob('spatial.pt')
        Guided.models=load_models(file,DATA['weights'])


def safety(index):
    load()
    rows=[]
    with old.rig() as args:
        for j,name in enumerate(CASES):
            if j%3!=index:
                continue
            for key in DATA['labels']:
                with patch.object(audit,'Fusion',Observer if key=='A' else Guided):
                    # A uses the 9y G branch.
                    row=audit.dry(args,name,DATA['safety_first']+j,'G' if key=='A' else key)
                rows.append(dict(row,arm=key))
    return [rows]


def worker(index):
    load()
    tables=[[] for _ in NAMES]
    with old.rig() as args:
        for i,item in enumerate(DATA['jobs'][JOB]):
            if i%3!=index:
                continue
            initial=None
            order=DATA['labels'][::(-1 if i%2 else 1)]
            for key in order:
                agents=[]
                def create(*a):
                    # Use the exact frozen 9y G config, including all hooks, on branch A.
                    if key=='A':
                        agent=Observer(*a)
                        original=agent.configure
                        agent.configure=lambda _:original('G')
                    else:
                        agent=Guided(*a)
                    agents.append(agent)
                    return agent
                with patch.object(old,'Adaptive',create):
                    batch=old.run(args,item,key)
                row=batch[0][0]
                initial=initial or row['initial']
                assert initial==row['initial']
                agent=agents[0]
                row.update(added=int(bool(getattr(agent,'dispatch_from',None))),
                           rescue=getattr(agent,'dispatch_from',None),sim_s=agent.sim)
                for dest,records in zip(tables[:8],batch,strict=True):
                    dest.extend(records)
                for dest,attribute in zip(tables[8:],('search','decisions')):
                    dest.extend(dict(track=row['track'],**x) for x in getattr(agent,attribute,[]))
                h.write(f'progress{index}.csv',tables[0])
    return tables


def main():
    import csv
    start=perf_counter()
    meta=dict(job=JOB,spec=filehash(Path('allocation.json')),config=old.ledger.CONFIG,
              detector=old.ledger.policy.DEPTH_SHA,python=sys.version)
    if DATA.get('safety_first'):
        old.parallel(safety,('safety',))
        with (h.OUT/'safety.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(CASES)*len(DATA['labels'])
        if any(int(x['danger']) or int(x['issued']) for x in rows):
            (h.OUT/'runtime.json').write_bytes(wire(dict(meta,blocked='negative',wall=perf_counter()-start)))
            return
    old.parallel(worker,NAMES)
    old.pack()
    (h.OUT/'runtime.json').write_bytes(wire(dict(meta,wall=perf_counter()-start,complete=True)))


if __name__=='__main__':
    main()
