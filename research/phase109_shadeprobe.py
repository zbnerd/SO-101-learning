"""Read-only occluder attribution from the original segmentation, never part of control."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import cv2
from phase09_expert_pack import unpack
from phase109_pancamera import rays
from phase109_evidence import INPUT,read,check,table,save


def mask(d,gt):
    origin,v=rays(d,'top')
    pose=gt['block_pose']
    rot=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
    local=(origin-pose[:3])@rot
    vec=v@rot
    safe=np.where(abs(vec)<1e-14,1e-14,vec)
    a,b=(-.014-local)/safe,(.014-local)/safe
    near=np.minimum(a,b).max(-1)
    far=np.maximum(a,b).min(-1)
    return (near>0)&(near<=far),near,origin,v


def inspect(raw,ev,cam,seed,mapping):
    i=ev['camera']
    d=raw[cam['source']]
    gt=raw[f'truth/seg{i}.npz']
    potential,near,o,v=mask(d,gt)
    actual=gt['block'].astype(bool)
    absent=potential&~actual
    assert not (actual&~potential).any()
    ref=o+v*d['top_ref'][...,None]
    item=raw[ev['source']]
    high=np.zeros_like(actual)
    for j in range(len(ev['prediction'])):
        m=item[f'mask{j}'].astype(bool)
        if (m&actual).any():
            high|=(cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8))>0)&(ref[...,2]>.05)
    out=dict(seed=seed,camera=i,tick=cam['step'],frame=cam['frame'],shift_mm=1000*o[1],
             projected=int(potential.sum()),seen=int(actual.sum()),hidden=int(absent.sum()),
             high=int(high.sum()),depth_verified=int((absent&(d['top']<near-.002)).sum()))
    for prefix,pix in (('hidden',absent),('high',high)):
        ids,counts=np.unique(gt['geom'][pix],return_counts=True)
        for k,n in zip(ids,counts):
            body=int(mapping[k]) if k>=0 else -1
            name=f'{prefix}_{body}'
            out[name]=out.get(name,0)+int(n)
    return out


def main():
    parents=json.loads(Path('parents.json').read_bytes())
    folders={sha256(p.read_bytes()).hexdigest():p.parent for p in INPUT.rglob('receipts.csv')}
    result=[]
    for job,pins in parents.items():
        root=folders[pins['files']['receipts.csv']]
        for k,v in pins['files'].items():
            check(root/k,v)
        for rec in read(root/'receipts.csv'):
            seed=int(rec['original'].split('_')[1])
            if seed not in pins['seeds']:
                continue
            block=root/rec['path']
            check(block/'index.json',rec['index'])
            check(block/'payload.zst',rec['payload'])
            data=dict(unpack(block))
            assert sha256(data['manifest.json']).hexdigest()==rec['manifest']
            mapping=data['truth/replay.npz']['geom_body']
            assert sha256(mapping.tobytes()).hexdigest()=='5d8aa4d37dc93b10e4487484a59f7cdb8545ec61ce227040446a939266724c3d'
            events=[json.loads(v) for v in data['sensor.jsonl'].splitlines()]
            cams={e['data']['index']:e['data'] for e in events if e['kind']=='camera'}
            for e in events:
                if e['kind']=='observation':
                    v=e['data']
                    result.append(inspect(data,v,cams[v['camera']],seed,mapping))
            del data
    table('pixels.csv',result)
    save('inputs.json',parents)


if __name__=='__main__':
    main()
