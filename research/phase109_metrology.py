"""Offline-only. Decode verified archives after execution. No controller imports."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from phase09_expert_pack import unpack
from phase109_evidence import INPUT,check,read,table,save


def tracking(physics):
    n=len(physics['ctrl'])
    if not n:
        return dict(samples=0)
    q,u=(np.asarray(physics[k])[:,0] for k in ('q','ctrl'))
    assert len(q)==len(u) and np.isfinite([q,u]).all()
    delta=np.abs(q-u)
    assert delta.max()<np.pi
    mm=2*np.hypot(50.,20.)*np.sin(delta/2)
    return dict(samples=n,peak_rad=delta.max(),peak_mm=mm.max(),p95_mm=np.percentile(mm,95),
                peak_step=int(mm.argmax()),peak_v_rad_s=np.abs(physics['v'][:,0]).max())


def pixels(data,seed):
    # Masks are evaluated only in the actual camera frames sampled by this policy.
    for line in data['sensor.jsonl'].splitlines():
        obj=json.loads(line)
        if obj['kind']!='observation':
            continue
        e=obj['data']
        k=e['camera']
        gt=data[f'truth/seg{k}.npz']
        masks=data[e['source']]
        for name in ('block','round_bin'):
            mask=gt[name]
            area=int(mask.sum())
            matches=[]
            for j,o in enumerate(e['prediction']):
                p=masks[f'mask{j}'].astype(bool)
                inter=int((p&mask).sum())
                if inter:
                    matches.append((inter/int((p|mask).sum()),inter,o['class_name'],o['status'],
                                    float(o['confidence']),int(p.sum())))
            iou,overlap,label,status,conf,total=max(matches,default=(0.,0,'none','none',0.,0))
            yield dict(seed=seed,camera=k,object=name,pixels=area,overlap=overlap,
                       pred_pixels=total,iou=iou,label=label,status=status,confidence=conf)


def main():
    parents=json.loads(Path('parents.json').read_bytes())
    folders={sha256(p.read_bytes()).hexdigest():p.parent for p in INPUT.rglob('receipts.csv')}
    tracks,frames=[],[]
    for job,meta in parents.items():
        root=folders[meta['files']['receipts.csv']]
        for f,h in meta['files'].items():
            check(root/f,h)
        for rec in read(root/'receipts.csv'):
            seed=int(rec['original'].split('_')[1])
            cal=seed in meta['calibration']
            assert cal or seed in meta['development']
            where=root/rec['path']
            check(where/'index.json',rec['index'])
            check(where/'payload.zst',rec['payload'])
            raw=dict(unpack(where))
            assert sha256(raw['manifest.json']).hexdigest()==rec['manifest']
            t=tracking(raw['sensor/physics.npz'])
            assert t['samples']==int(rec['samples'])
            tracks.append(dict(job=job,seed=seed,part='calibration' if cal else 'development',
                               payload=rec['payload'],**t))
            if not cal:
                frames.extend(pixels(raw,seed))
            del raw
    assert len({r['seed'] for r in tracks})==len(tracks)==120
    table('tracking.csv',tracks)
    table('pixels.csv',frames)
    save('inputs.json',parents)


if __name__=='__main__':
    main()
