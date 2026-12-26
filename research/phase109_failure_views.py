"""Static replay. Compare depth-strip vetoes to hidden area on a separate label render."""
from collections import Counter
from pathlib import Path
import sys
import cv2
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_observations import OUT,read,write


def size_test(xyz,mask):
    """Trace the early continue branches of carry_bin.destination. This cannot grant clearance."""
    rim = xyz[mask & (xyz[:,:,2]>.043) & (xyz[:,:,2]<.055),:2]
    d = dict(rim_px=len(rim))
    if mask.sum()<650 or len(rim)<60:
        return dict(d,size_test='component' if mask.sum()<650 else 'rim')
    center,outer,_ = cv2.minAreaRect(rim.astype(np.float32))
    std = np.std(np.linalg.norm(rim-center,axis=1))
    if std<.005:
        x,y = rim.T
        a,b,c = np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]
        outer = [2*(np.sqrt(c+a*a+b*b)+.002)]*2
    size = 'pass' if min(outer)>.17 and .19<max(outer)<.223 else 'extent'
    return dict(d,size_test=size,short_mm=1000*min(outer),long_mm=1000*max(outer),
                std_mm=std*1000,fit='round' if std<.005 else 'rect')


def masks(t,r,scene,seed,frame):
    from phase09_gates_probe import frame_truth
    from phase09_instances import components
    from phase09_carry_bin import cloud
    data,refs = t.snapshot(r,seed,frame)
    depth,cam = data['top']
    xyz = cloud((data,refs))[0]
    fg = refs['top']-depth>.002
    regions = components(fg)
    orphan = int(fg.sum()-sum(m.sum() for m in regions))
    evidence = []
    for n,mask in enumerate(regions):
        strip = cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
        y,x = np.nonzero(strip)
        z = (cam.origin+cam.rays(np.c_[x,y])*refs['top'][y,x,None])[:,2]
        high = np.zeros_like(mask)
        high[y,x] = z>.05
        evidence.append((n,mask,high,size_test(xyz,mask)))
    # Only after the exact strip decision. Geometry labels cannot select a view or grant entry.
    image,labels = frame_truth(t,r,scene)
    rows = []
    for n,mask,high,size in evidence:
        name = max(labels,key=lambda k:(mask & labels[k][0]).sum())
        visible,total,fraction = labels[name]
        ids = image[high]
        bodies = Counter(t.m.body(t.m.geom_bodyid[i]).name for i in ids if i>=0)
        rows.append(dict(seed=seed,shift=t.m.cam_pos[t.top,1],frame=frame,idx=n,
             pixels=mask.sum(),orphan=orphan,high_px=high.sum(),on_mask_px=(mask&high).sum(),
             label=name,visible_px=visible.sum(),full_px=total.sum(),hidden=fraction,**size,
             overlap=(mask&visible).sum(),bodies='|'.join(f'{b}={c}' for b,c in sorted(bodies.items()))))
    return rows


def replay(args):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    from phase09_gates_control import view
    t,r,_,_ = args
    rows = []
    for item in read(OUT/'first19.csv'):
        seed = int(item['seed'])
        if seed not in (5942202,5943002,5943004):
            continue
        scene = layout(item)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        assert stamp(t,scene.shape)==item['initial']
        offsets = [0.,-.17,.17] if not item['selected'] else [view.CAMERAS[item['selected']]]
        for idx,delta in enumerate(offsets):
            with view.shift(t,delta):
                for f in ([idx*100] if seed==5942202 else range(3)):
                    rows.extend(masks(t,r,scene,seed,f))
        assert stamp(t,scene.shape)==item['initial'] and t.d.time==0
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'visibility.csv',replay(args))
