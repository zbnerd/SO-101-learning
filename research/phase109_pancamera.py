"""Post hoc pixel evidence in the saved cameras. Never used to select scenes or actions."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from phase09_expert_pack import unpack
from phase109_evidence import INPUT,check,read,table,save


def rays(d,name):
    cal=d[name+'_cal']
    h,w=d[name].shape
    v,u=np.indices((h,w))
    k=2*np.tan(np.deg2rad(cal[-1]/2))/h
    return cal[:3],np.stack(((u-(w-1)/2)*k,((h-1)/2-v)*k,-np.ones_like(v)),axis=-1)@cal[3:12].reshape(3,3).T


def inspect(d,gt):
    origin,ray=rays(d,'top')
    pose=gt['block_pose']
    rot=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
    local=(origin-pose[:3])@rot
    vec=ray@rot
    v=np.where(np.abs(vec)<1e-14,1e-14,vec)
    a,b=(-.014-local)/v,(.014-local)/v
    near=np.minimum(a,b).max(-1)
    far=np.maximum(a,b).min(-1)
    potential=(near>0)&(near<=far)
    seen=gt['block'].astype(bool)
    usable=seen&((d['top_ref']-d['top'])>.002)
    n,_,stats,_=cv2.connectedComponentsWithStats(usable.astype(np.uint8),8)
    return dict(potential=int(potential.sum()),visible=int(seen.sum()),outside=int((seen&~potential).sum()),
                usable=int(usable.sum()),component=int(stats[1:,4].max()) if n>1 else 0)


def front(d,gt):
    origin,ray=rays(d,'front')
    points=origin+ray*d['front'][...,None]
    p=gt['block_pose'][:3]+[0,0,.014]
    high=((d['front_ref']-d['front'])>.002)&(points[...,2]>p[2]+.006)
    nearby=high&(np.linalg.norm(points[...,:2]-p[:2],axis=2)<.065)
    bin_xy=gt['round_bin_pose'][:2]
    rim=np.linalg.norm(points[...,:2]-bin_xy,axis=2)
    return dict(nearby=int(nearby.sum()),rim_band=int((nearby&(rim>=.099)&(rim<=.106)&
                (points[...,2]>.033)&(points[...,2]<.050)).sum()))


def run():
    parents=json.loads(Path('parents.json').read_bytes())
    roots={sha256(p.read_bytes()).hexdigest():p.parent for p in INPUT.rglob('receipts.csv')}
    rows,checks=[],[]
    for job,meta in parents.items():
        root=roots[meta['files']['receipts.csv']]
        for f,h in meta['files'].items():
            check(root/f,h)
        stages=read(root/'stages.csv')
        for rec in read(root/'receipts.csv'):
            seed=int(rec['original'].split('_')[1])
            if seed not in meta['development']:
                continue
            where=root/rec['path']
            check(where/'index.json',rec['index'])
            raw=dict(unpack(where))
            assert sha256(raw['manifest.json']).hexdigest()==rec['manifest']
            events=[json.loads(line) for line in raw['sensor.jsonl'].splitlines()]
            refresh={int(x['commands']) for x in stages if x['original']==rec['original'] and x['state']=='REOBSERVE'}
            cameras={e['data']['camera'] for e in events if e['kind']=='observation'}
            for ev in events:
                if ev['kind']!='camera':
                    continue
                e=ev['data']
                i=e['index']
                depth=raw[e['source']]
                truth=raw[f'truth/seg{i}.npz']
                if i in cameras:
                    rows.append(dict(seed=seed,camera=i,step=e['step'],**inspect(depth,truth)))
                if e['step'] in refresh:
                    checks.append(dict(seed=seed,camera=i,step=e['step'],**front(depth,truth)))
            del raw
    table('coverage.csv',rows)
    table('front.csv',checks)
    save('inputs.json',parents)


if __name__=='__main__':
    run()
