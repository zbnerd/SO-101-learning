"""Stationary necessary conditions for simultaneous visibility. No learned labels or commands."""
from pathlib import Path
import sys
import cv2
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_observations import OUT as FIRST,read,write
OUT = ROOT/'results/phase10-views-v1'


def footprint(packet):
    from phase09_instances import components
    from phase09_carry_bin import cloud
    xyz,blank,fg = cloud(packet)
    masks = sorted(components(fg),key=lambda m:-int(m.sum()))
    row = dict(count=len(masks),orphan=int(fg.sum()-sum(m.sum() for m in masks)))
    for key,m in zip(('large','small'),masks):
        strip = cv2.dilate(m.astype('uint8'),np.ones((5,5),'uint8'))>0
        edge = strip[[0,-1]].any() or strip[:,[0,-1]].any()
        row[key+'_high'] = int((blank[strip,2]>.05).sum())
        row[key+'_edge'] = int(edge)
        row[key+'_px'] = int(m.sum())
    return row


def grid(args):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    from phase09_gates_control import view
    from phase109_shell import certified
    t,r,_,_ = args
    rows = []
    for item in read(FIRST/'first19.csv'):
        seed = int(item['seed'])
        if seed not in (5943002,5943004):
            continue
        scene = layout(item)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        start = t.m.cam_pos[t.top].copy()
        assert stamp(t,scene.shape)==item['initial']
        for dx in [0]+[v for j in range(50,351,50) for v in (-j,j)]:
            for dy in range(-220,221,20):
                t.m.cam_pos[t.top] = start+np.array([dx,dy,0])/1000
                t.mj.mj_forward(t.m,t.d)
                packet,(b,status) = view.observe(t,r,seed,75)
                v = footprint(packet)
                ok = status=='clear' and certified(b)
                necessary = (ok and v['count']==2 and not v['orphan']
                             and all(not v[k] for k in ('small_high','large_high','small_edge','large_edge')))
                rows.append(dict(seed=seed,dx=dx,dy=dy,status=status,rim=int(ok),necessary=int(necessary),**v))
            batch = rows[-23:]
            print(seed,dx,[x['dy'] for x in batch if x['necessary']],flush=True)
        t.m.cam_pos[t.top] = start
        t.mj.mj_forward(t.m,t.d)
        assert stamp(t,scene.shape)==item['initial'] and t.d.time==0
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'grid.csv',grid(args))
