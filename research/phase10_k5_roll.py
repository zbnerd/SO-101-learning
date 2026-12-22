"""ICROS 2027. Use live Whole predictions, with one five-pixel square instead of three."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import phase10_loop_sensor as sensor
from phase10_loop_roll import (Trace, DATA, JOB, ledger, h, run, score, rig, frozen, parallel,
                               pack, NAMES, THRESHOLD)


def five(foreground, mask):
    if mask.shape!=(96,128) or mask.dtype!=np.bool_:
        raise ValueError('unexpected Whole mask')
    band=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8),iterations=1)
    return foreground & cv2.resize(band,foreground.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)


def trial(args,item,key,net):
    trace=Trace(key,net)
    with trace.active(),patch.object(sensor,'propose',five):
        rows=run.run(args,item,key)
    row=rows[0][0]
    packet=score(trace,row)
    assert trace.agent.__class__.__name__=='Plain'
    assert int(row['steps'])<=18000 and packet
    for sample,mask in trace.samples:
        if key=='C':
            assert mask is not None and sample['done_ms']>=sample['capture_ms']
            with np.load(trace.agent.tape.db.dst/'sensor'/f"native{sample['packet']}.npz") as z:
                small=cv2.resize(z['top'],sensor.SIZE,interpolation=cv2.INTER_AREA)
                assert sha256(small).hexdigest()==sample['rgb_sha']
        else:
            assert mask is None
    more=[getattr(trace.agent,'checklog',[]),getattr(trace.agent,'decisions',[]),packet,trace.adoptions]
    receipt=rows[7][0]
    archive=h.OUT/receipt['path']
    assert ledger.filehash(archive/'index.json')==receipt['index']
    assert ledger.filehash(archive/'payload.zst')==receipt['payload']
    row.update(cohort=item['cohort'],position=item['arms'].index(key)+1,kernel=5 if key=='C' else 0,
               model=DATA['weight'] if key=='C' else None,actual_calls=len(packet) if key=='C' else 0)
    return [*rows,*[[dict(track=row['track'],**r) for r in group] for group in more]]


def cached(args,item,key,net):
    track=f"{item['group']}_{item['seed']}_{key}"
    root=h.OUT/'verified'
    root.mkdir(exist_ok=True)
    rec=root/(track+'.json')
    frame=h.OUT/(track+'.npz')
    spec=ledger.filehash(Path('allocation.json'))
    if rec.exists():
        saved=json.loads(rec.read_bytes())
        assert saved['spec']==spec
        data=saved['tables']
        bill=data[7][0]
        assert data[0][0]['track']==track and ledger.filehash(frame)==data[0][0]['sha256']
        for filename,field in [('index.json','index'),('payload.zst','payload')]:
            assert ledger.filehash(h.OUT/bill['path']/filename)==bill[field]
        return data
    result=trial(args,item,key,net)
    tmp=rec.with_suffix('.tmp')
    tmp.write_bytes(ledger.wire(dict(spec=spec,tables=result)))
    assert json.loads(tmp.read_bytes())['tables'][0][0]['track']==track
    tmp.replace(rec)
    return result


def worker(i):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ledger.ROOT=Path('/kaggle/temp/episodes')
    net=frozen(DATA)
    tables=[[] for name in NAMES[:-1]]
    with rig() as args:
        if not i:
            import ultralytics
            (h.OUT/'runtime.json').write_text(json.dumps(dict(job=JOB,python=sys.version,
                mujoco=args[0].mj.__version__,torch=str(torch.__version__),opencv=cv2.__version__,
                numpy=np.__version__,ultralytics=ultralytics.__version__,weight=DATA['weight'],
                allocation=ledger.filehash(Path('allocation.json')),depth=ledger.policy.DEPTH_SHA,
                workers=3,confidence=THRESHOLD,dt=args[0].m.opt.timestep,hz=30,deadline=30,
                kernel=5,passes=1)))
        for item in DATA['jobs'][JOB][i::3]:
            initial=item.get('prior')
            for key in item['arms']:
                result=cached(args,item,key,net)
                row=result[0][0]
                if initial is None:
                    initial=row['initial']
                assert initial==row['initial']
                for dest,src in zip(tables,result,strict=True):
                    dest.extend(src)
                h.write(f'progress{i}.csv',tables[0])
    return tables


if __name__=='__main__':
    import phase05_yolo_check as pin
    start=perf_counter()
    Path('/kaggle/temp/so101_yolo_cpu/Ultralytics').mkdir(exist_ok=True,parents=True)
    os.environ.update(YOLO_OFFLINE='True',YOLO_AUTOINSTALL='False',PIP_QUIET='1')
    pin.install(next(pin.ROOT.rglob(pin.WHEEL)))
    parallel(worker,NAMES[:-1])
    stats=h.OUT/'runtime.json'
    for f in (h.OUT/'verified').glob('*.json'):
        trial_data=json.loads(f.read_bytes())['tables'][0][0]
        assert trial_data['steps']<=18000
    pack()
    stats.write_text(json.dumps(dict(json.loads(stats.read_bytes()),wall=perf_counter()-start)))
