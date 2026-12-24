"""Versioned private CPU task rollouts. Negative controls are non-dispatching."""
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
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
        if 'B' in DATA['labels']:
            import joblib
            from phase10_zone_policy import Policy
            card,=Path('/kaggle/input').rglob('affordance.joblib')
            assert filehash(card)==DATA['weight']
            Policy.previous=joblib.load(card)


def controller(key):
    if key=='A':
        return Observer
    if key=='C':
        return Guided
    from phase10_zone_policy import Policy
    return Policy


def safety(index):
    load()
    rows=[]
    with old.rig() as args:
        for j,name in enumerate(CASES):
            if j%3!=index:
                continue
            for key in DATA['labels']:
                with patch.object(audit,'Fusion',controller(key)):
                    # A uses the 9y G branch.
                    row=audit.dry(args,name,DATA['safety_first']+j,'G' if key=='A' else key)
                rows.append(dict(row,arm=key))
    return [rows]


def worker(index):
    load()
    import json
    vetoed=set(json.loads((h.OUT/'exclusions.json').read_text()))
    tables=[[] for _ in NAMES]
    with old.rig() as args:
        for i,item in enumerate(DATA['jobs'][JOB]):
            if i%3!=index:
                continue
            initial=None
            order=DATA['labels'][::(-1 if i%2 else 1)]
            for key in order:
                if key in vetoed:
                    continue
                agents=[]
                def create(*a):
                    # Use the exact frozen 9y G config, including all hooks, on branch A.
                    if key=='A':
                        agent=Observer(*a)
                        original=agent.configure
                        agent.configure=lambda _:original('G')
                    else:
                        agent=controller(key)(*a)
                    go=agent.go
                    def capture(stage):
                        go(stage)
                        if stage=='ESTIMATE_POSE' and not hasattr(agent,'initial_dest'):
                            agent.initial_dest=(agent.first.name,agent.first.center.copy())
                    agent.go=capture
                    agents.append(agent)
                    return agent
                with patch.object(old,'Adaptive',create):
                    batch=old.run(args,item,key)
                row=batch[0][0]
                initial=initial or row['initial']
                assert initial==row['initial']
                agent=agents[0]
                # All reference geometry is consulted only after the roll has finished.
                correct=False
                error=None
                if hasattr(agent,'initial_dest'):
                    shape,center=agent.initial_dest
                    error=float(np.linalg.norm(center-[row['dest_x'],row['dest_y']])*1000)
                    correct=error<=10 and shape==row['shape'] and bool(row['selected'])
                row.update(checked_observation=int(correct),bin_error_mm=error)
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
    if DATA.get('shadow'):
        from phase10_zone_sweep import sweep
        old.parallel(sweep,('tree','budgets','proposals','routes'))
        meta['shadow_s']=perf_counter()-start
    excluded=[]
    if DATA.get('safety_first'):
        old.parallel(safety,('safety',))
        with (h.OUT/'safety.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(CASES)*len(DATA['labels'])
        excluded=sorted({x['arm'] for x in rows if int(x['danger']) or int(x['issued'])})
    (h.OUT/'exclusions.json').write_bytes(wire(excluded))
    meta.update(excluded=excluded,weights=DATA.get('weights'))
    if set(DATA['labels'])==set(excluded):
        (h.OUT/'runtime.json').write_bytes(wire(dict(meta,blocked='negative',wall=perf_counter()-start)))
        return
    old.parallel(worker,NAMES)
    old.pack()
    (h.OUT/'runtime.json').write_bytes(wire(dict(meta,wall=perf_counter()-start,complete=True)))


if __name__=='__main__':
    main()
