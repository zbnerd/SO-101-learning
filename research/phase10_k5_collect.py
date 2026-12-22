"""Verify saved v1 notebook, 9u receipts, original replay integrity, and K5-specific controls."""
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import phase10_loop_collect as previous
from phase10_k5_cpu import OUT, FIG, FROZEN, OLD_RUN, FINAL, PROGRAM, WEIGHTS, digest, load, read, sources


def audit(job):
    plan=load(FROZEN)
    assert plan['program']==digest(PROGRAM) and plan['sources']==sources()
    assert digest(FINAL)==plan['previous']
    root=OUT/job
    card=load(root/'run.json')
    assert card['private'] and not card['gpu'] and card['id']=='geekdele/so101-rpl-'+job
    for f,sha in card['sha256'].items():
        assert digest((FIG if f=='replay.zip' else OUT)/job/f)==sha
    assert WEIGHTS in card['inputs']
    info=load(root/'runtime.json')
    assert info['job']==job and info['allocation']==digest(FROZEN)
    original=load(OLD_RUN/'loop-a/runtime.json')
    for k in ('weight','depth','confidence','dt','hz','deadline','mujoco','ultralytics','opencv','numpy','torch'):
        assert info[k]==original[k],k
    assert info['kernel']==5 and info['passes']==1
    trials=read(root/'trials.csv')
    frames=read(root/'observations.csv')
    prior=load(FROZEN)['jobs'][job]
    lookup={str(r['seed']):r for r in prior}
    ids={(s,k) for s,r in lookup.items() for k in r['arms']}
    assert len(trials)==len(ids)==120
    previous.observations(trials,frames,read(root/'adoptions.csv'))
    packets=defaultdict(list)
    for pkt in frames:
        packets[pkt['track']].append(pkt)
    by_seed={}
    for x in trials:
        s,k=x['seed'],x['policy']
        ids.remove((s,k))
        item=lookup[s]
        assert (item['cohort'],item['scene'],item['group'])==(x['cohort'],x['scene'],x['group'])
        assert item['arms'][int(x['position'])-1]==k
        assert x['initial']==by_seed.setdefault(s,x['initial'])==item.get('prior',x['initial'])
        assert f"verified/{x['track']}.json" in card['remote']
        assert x['model']==(plan['weight'] if k=='C' else '')
        assert int(x['kernel'])==(5 if k=='C' else 0)
        trace=packets[x['track']]
        assert trace[0]['state']=='OBSERVE' and int(trace[0]['step'])==0
        assert int(x['actual_calls'])==(len(trace) if k=='C' else 0)
        assert all(float(p['net_ms'])>0 and float(p['rgb_ms'])>0 for p in trace if k=='C')
        if x['transfer']=='1':
            assert any(p['state']=='VERIFY_DESTINATION' and int(p['step'])>0 for p in trace)
    assert not ids
    return trials,frames


def collect(base,job):
    assert job in load(FROZEN)['jobs']
    if (OUT/job/'run.json').exists():
        return audit(job)
    with patch.multiple(previous,OUT=OUT,FIG=FIG,FINAL=FROZEN):
        previous.collect(base,job,1)
    return audit(job)


if __name__=='__main__':
    t,f=collect(Path(sys.argv[1]),sys.argv[2])
    print(len(t),len(f))


def validate_saved(job):
    """Check the reduced native replay even if already collected, without network access."""
    from io import BytesIO
    from zipfile import ZipFile
    import numpy as np
    trials,frames=audit(job)
    root=OUT/job
    info=load(root/'run.json')
    with patch.object(previous.prior,'allocation',return_value=FROZEN):
        previous.prior.check(trials,read(root/'receipts.csv'),set(info['remote']),job)
    with ZipFile(FIG/job/'replay.zip') as archive:
        assert len(archive.namelist())==len(trials)
        for row in trials:
            with np.load(BytesIO(archive.read(row['track']+'.npz')),allow_pickle=False) as data:
                previous.verify(row,data)
    return len(trials)
