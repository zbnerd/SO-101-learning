"""Evaluate archived camera decisions offline. Only numeric measurements leave the archive."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from phase09_expert_pack import unpack
from phase109_evidence import INPUT,check,read,table,save
from phase109_pancamera import inspect,rays
from phase109_glimpsefront import extent,witness


def points(d,k):
    o,v=rays(d,k)
    return o+v*d[k][...,None],o+v*d[k+'_ref'][...,None],d[k+'_ref']-d[k]>.002


def cloud(d,k):
    a,_,fg=points(d,k)
    return a[fg]


def detections(d,gt,masks,entry):
    _,ref,fg=points(d,'top')
    block=gt['block'].astype(bool)
    dest=gt['round_bin'].astype(bool)
    seen=np.zeros_like(fg)
    row=inspect(d,gt)
    items=entry['prediction']
    row.update(objects=len(items),labels='|'.join(o['class_name'] for o in items))
    bits=[]
    for j,o in enumerate(items):
        m=masks[f'mask{j}'].astype(bool)
        seen|=m
        bits.append(m)
    free=fg&~seen
    row.update(orphan=int(free.sum()),orphan_block=int((free&block).sum()),
               orphan_bin=int((free&dest).sum()))
    assert row['orphan']==int(entry['unclassified'])
    for name,mask,tag in [('block',block,'b'),('round_bin',dest,'d')]:
        center=gt[name+'_pose'][:3]
        row[tag+'_pixels']=int(mask.sum())
        row[tag+'_tx']=1000*center[0]
        row[tag+'_ty']=1000*center[1]
        row[tag+'_tz']=1000*center[2]
        score,inter,j=max(((int((mask&m).sum())/int((mask|m).sum()),int((mask&m).sum()),j)
                           for j,m in enumerate(bits)),default=(0,0,-1))
        if not inter:
            continue
        obj=items[j]
        m=bits[j]
        pos=np.array(obj['position'])
        comp=dict(idx=j,name=obj['class_name'],status=obj['status'],p=obj['confidence'],
                  confirmed=int(obj['confirmed']),iou=score,intersection=inter,area=int(m.sum()),
                  dx=1000*(pos[0]-center[0]),dy=1000*(pos[1]-center[1]),
                  x=1000*pos[0],y=1000*pos[1],z=1000*pos[2],err=1000*np.linalg.norm(pos[:2]-center[:2]))
        for size in (1,3,5):
            strip=cv2.dilate(m.astype(np.uint8),np.ones((size,size),np.uint8))>0
            heights=ref[...,2][strip]
            comp[f'high{size}']=int((heights>.05).sum())
        comp['max_z']=1000*heights.max()
        assert (obj['status']=='occluded')==(comp['high5']>0)
        row.update({tag+'_'+k:v for k,v in comp.items()})
    return row


def measure_rim(d,gt):
    xyz,_,mask=points(d,'top')
    n,ids,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    row=dict(foreground=int(mask.sum()),bin_px=int(gt['round_bin'].sum()),
             max_z=1000*xyz[...,2][mask].max() if mask.any() else '')
    if n<=1:
        return row
    pts=xyz[ids==1+np.argmax(stats[1:,4])]
    rim=pts[(pts[:,2]>.043)&(pts[:,2]<.055)]
    row.update(largest=len(pts),rim=len(rim))
    if len(rim)<1:
        return row
    center,outer,_=cv2.minAreaRect(rim[:,:2].astype(np.float32))
    sd=np.std(np.linalg.norm(rim[:,:2]-center,axis=1))
    if sd<.005:
        x,y=rim[:,:2].T
        a,b,c=np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]
        center=np.array([a,b])
        outer=np.full(2,2*(np.sqrt(c+a*a+b*b)+.002))
    theta=np.arctan2(*(rim[:,:2]-center).T[::-1])
    row.update(sd=sd*1000,outer_min=min(outer)*1000,outer_max=max(outer)*1000,
               occupied_sectors=int(np.count_nonzero(np.histogram(theta,32,(-np.pi,np.pi))[0])),
               center_error=1000*np.linalg.norm(center-gt['round_bin_pose'][:2]))
    return row


def associate(cameras,raw,events,log):
    first=next(v for v in log if v['kind']=='first' and v['center_x'])
    b=np.array([float(first[k]) for k in ('center_x','center_y')])
    g=next(v for v in log if v['kind']=='glimpse')
    v=next(c for c in cameras.values() if c['frame']==0 and c['step']==0 and
           abs(raw[c['source']]['top_cal'][1]-float(g['shift']))<1e-6)
    d=raw[v['source']]
    pts=[]
    for k in ('front','top'):
        p=cloud(d,k)
        pts.append(p[np.linalg.norm(p[:,:2]-b,axis=1)>.117])
    assert [len(a) for a in pts]==[int(g[k]) for k in ('front_n','top_n')]
    xy=witness(*pts)
    last=events[-1]
    o,=[a for a in last['prediction'] if a['class_name']=='block']
    p=np.array(o['position'][:2])
    truth=raw["truth/seg%d.npz"%last['camera']]['block_pose'][:2]
    return dict(camera=last['camera'],source=v['index'],dist=1000*np.linalg.norm(p-xy),
                cap_error=1000*np.linalg.norm(xy-truth),block_error=1000*np.linalg.norm(p-truth),
                front=extent(pts[0],p)*1000,top=extent(pts[1],p)*1000,confirmed=int(o['confirmed']))


def front_veto(cameras,raw,events,tick):
    anchor=events[-1]
    o,=[v for v in anchor['prediction'] if v['class_name']=='block']
    p=np.array(o['top'])
    radius=.5*np.linalg.norm(o['dimensions'][:2])+.023
    src=cameras[anchor['camera']+1]
    now=next(v for v in cameras.values() if v['step']==tick)
    def patch(cam):
        points=cloud(raw[cam['source']],'front')
        near=(np.linalg.norm(points[:,:2]-p[:2],axis=1)<radius)&(abs(points[:,2]-p[2])<.003)
        loc=cv2.minAreaRect(np.float32(points[near,:2]*1000))[0]
        return points,np.array(loc)/1000,int(near.sum())
    _,ca,na=patch(src)
    pts,cb,nb=patch(now)
    pred=p+np.r_[cb-ca,0.]
    gt=raw["truth/seg%d.npz"%now['index']]
    actual=gt['block_pose'][:3]+[0.,0.,.014]
    rr=np.linalg.norm(pts[:,:2]-gt['round_bin_pose'][:2],axis=1)
    rim=(rr>=.099)&(rr<=.106)&(pts[:,2]>.033)&(pts[:,2]<.050)
    row=dict(camera=now['index'],reference=src['index'],original=na,current=nb,
             xy_error=1000*np.linalg.norm(pred[:2]-actual[:2]),z_error=1000*(pred[2]-actual[2]))
    for k,ref in [('pred',pred),('true',actual)]:
        dist=np.linalg.norm(pts[:,:2]-ref[:2],axis=1)
        high=pts[:,2]>ref[2]+.006
        hit=high&(dist<.065)
        row.update({k+'_n':int(hit.sum()),k+'_rim':int((hit&rim).sum()),
                    k+'_near':1000*dist[high].min() if high.any() else '',
                    k+'_high':1000*(pts[hit,2].max()-ref[2]) if hit.any() else ''})
    return row


def run():
    parents=json.loads(Path('parents.json').read_bytes())
    folders={sha256(p.read_bytes()).hexdigest():p.parent for p in INPUT.rglob('receipts.csv')}
    frames,rims,fronts,associations=[],[],[],[]
    for job,data in parents.items():
        root=folders[data['files']['receipts.csv']]
        for k,h in data['files'].items():
            check(root/k,h)
        stages=read(root/'stages.csv')
        records=read(root/'sensing.csv')
        trials={r['original']:r for r in read(root/'trials.csv')}
        for rec in read(root/'receipts.csv'):
            key=rec['original']
            t=trials[key]
            seed=int(t['seed'])
            if seed not in data['seeds']:
                continue
            path=root/rec['path']
            check(path/'index.json',rec['index'])
            check(path/'payload.zst',rec['payload'])
            raw=dict(unpack(path))
            assert sha256(raw['manifest.json']).hexdigest()==rec['manifest']
            entries=[json.loads(v) for v in raw['sensor.jsonl'].splitlines()]
            cams={e['data']['index']:e['data'] for e in entries if e['kind']=='camera'}
            obs=[e['data'] for e in entries if e['kind']=='observation']
            log=[x for x in records if x['original']==key]
            for e in obs:
                i=e['camera']
                c=cams[i]
                d=raw[c['source']]
                frames.append(dict(seed=seed,camera=i,tick=c['step'],frame=c['frame'],
                     shift=1000*d['top_cal'][1],**detections(d,raw[f'truth/seg{i}.npz'],raw[e['source']],e)))
            for i,c in cams.items():
                if c['frame']==75 and t['reason'] in ('glimpse_unverified','pair_unverified'):
                    d=raw[c['source']]
                    rims.append(dict(seed=seed,camera=i,tick=c['step'],shift=1000*d['top_cal'][1],
                                     **measure_rim(d,raw[f'truth/seg{i}.npz'])))
            if t['reason']=='view_obstacle':
                tick=next(int(s['commands']) for s in stages if s['original']==key and s['state']=='REOBSERVE')
                fronts.append(dict(seed=seed,**front_veto(cams,raw,obs,tick)))
            if t['reason']=='identity_conflict':
                associations.append(dict(seed=seed,**associate(cams,raw,obs,log)))
            del raw
        print(job,len(frames),len(rims),len(fronts),len(associations),flush=True)
    for name,rows in [('frames',frames),('rim',rims),('front',fronts),('association',associations)]:
        table(name+'.csv',rows)
    save('inputs.json',parents)


if __name__=='__main__':
    run()
