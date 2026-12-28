"""Phase 10.10. Generate calibrated depth inputs and separate MuJoCo labels without actuation."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import json
import multiprocessing as mp

import numpy as np
from scipy.spatial import cKDTree

from phase109_collect import ROOT, init, local_rig
from phase109_firstgate import gap_mm
from phase109_sim import FINAL, initial
from phase109_recovery_score import write, save, read

OUT = ROOT/'results/phase10-perception-v1'
SPLITS = {'train': (6501000, 3000), 'near': (6801000, 900),
          'val': (6601000, 800), 'test': (6701000, 1600)}
STEP = .015
END = np.array([-120, -90, -60, -30, 30, 60, 90, 120])
PAN = np.arange(-120,121)*STEP
FLOOR = np.mgrid[-8:9,-8:9].reshape(2,-1).T*.005
CORNERS = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])


def swept(values, op=np.min):
    return np.array([op(values[120+min(0,k):121+max(0,k)]) for k in END])


def separation(xy, axes, size, walls, basis, half):
    """Exact xy gap between each shoulder rectangle and the union of sidewall boxes.

    Local unit vectors are columns. For disjoint rectangles a closest vertex-edge
    pair exists. The separating-axis test also covers crossing edges without an
    interior vertex. The caller checks overlap of the two vertical intervals.
    """
    delta = walls[None]-xy[:,None]
    a = np.einsum('nwi,nij->nwj',delta,axes)
    b = np.einsum('nwi,wij->nwj',-delta,basis)
    product = np.einsum('nij,wik->nwjk',axes,basis)
    outside_a = abs(a)-size-(abs(product)@half)
    outside_b = abs(b)-half-(abs(product).swapaxes(-1,-2)@size)
    overlap = (outside_a.max(-1)<=0) & (outside_b.max(-1)<=0)
    def vertex_gap(offset, rot, from_size, to_size):
        points = offset[:,:,None,:]+(rot@(CORNERS*from_size).T).swapaxes(-1,-2)
        excess = np.maximum(abs(points)-to_size,0.)
        return np.square(excess).sum(-1).min(-1)
    d2 = np.minimum(vertex_gap(a,product,half,size),
                    vertex_gap(b,product.swapaxes(-1,-2),size,half))
    return np.sqrt(np.where(overlap,0.,d2).min(1))*1000


def teacher(t):
    """The active collision geom in the sensor rig differs from the planning rig."""
    m,d,mj = t.m,copy(t.d),t.mj
    ids = np.flatnonzero((m.geom_bodyid==m.body('shoulder').id)&(m.geom_contype!=0))
    box, = [i for i in ids if np.allclose(m.geom_size[i],[.038,.025,.020])]
    sides = t.geoms['round_bin'][1:]
    assert len(sides)==32 and np.all(m.geom_type[sides]==mj.mjtGeom.mjGEOM_BOX)
    half = m.geom_size[sides[0],:2].copy()
    assert np.allclose(m.geom_size[sides,:2],half)
    assert np.all(d.geom_xmat[sides,8]>.999999)
    assert abs(d.geom_xmat[box,6])>.999999
    assert d.geom_xpos[box,2]-.038 < (d.geom_xpos[sides,2]+m.geom_size[sides,2]).min()
    loc = d.geom_xpos[sides,:2].copy()
    axes = d.geom_xmat[sides].reshape(-1,3,3)[:,:2,:2].copy()
    tests = set(map(int,sides))
    centers = np.empty((len(PAN),2))
    rotations = np.empty((len(PAN),2,2))
    contact = np.zeros(len(PAN),bool)
    for i,q in enumerate(PAN):
        d.qpos[t.qa[0]] = q
        mj.mj_fwdPosition(m,d)
        centers[i] = d.geom_xpos[box,:2]
        rotations[i] = d.geom_xmat[box].reshape(3,3)[:2,1:]
        for u,v in d.contact.geom:
            if (u==box and v in tests) or (v==box and u in tests):
                contact[i] = True
                break
    gap = separation(centers,rotations,m.geom_size[box,1:],loc,axes,half)
    assert not contact[120] and not np.any((gap>1e-5)&contact)
    return gap, contact


def take(t,r,d,side):
    """Either of two fixed sensors, no tracking of task objects."""
    j = t.top
    if side:
        axis = np.array([.49,0.,.87])
        origin = np.array([.13,0,0])+axis
        axis /= np.linalg.norm(axis)
        up = np.array([0.,1.,0.])
        rot = np.column_stack((np.cross(up,axis),up,axis))
        d.cam_xpos[j] = origin
        d.cam_xmat[j] = rot.ravel()
    origin = d.cam_xpos[j].copy()
    rot = d.cam_xmat[j].reshape(3,3).copy()
    r.update_scene(d,camera='top',scene_option=t.opts)
    z = r.render().copy()
    return z,origin,rot,float(t.m.cam_fovy[j])


def cloud(observation,ref,noise):
    depth,o,rot,fovy = observation
    z = depth+noise
    h,w = z.shape
    v,u = np.nonzero(ref-z>.002)
    k = 2*np.tan(np.deg2rad(fovy/2))/h
    rays = np.stack(((u-(w-1)/2)*k, ((h-1)/2-v)*k, -np.ones(len(v))),1)
    return o+(rays@rot.T)*z[v,u,None]


def fit(points):
    """Sensor-only proposal and geometric comparator, never used as a training label."""
    rim = points[(points[:,2]>.043)&(points[:,2]<.055),:2]
    if len(rim)<3:
        return None
    x,y = rim.T
    a,b,c = np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]
    return np.array([a,b]),np.sqrt(max(0,c+a*a+b*b))+.002


def raster(points,lower,span,n):
    idx = np.floor((points[:,:2]-lower)*n/span).astype(int)
    good = (idx.min(1)>=0)&(idx.max(1)<n)
    img = np.zeros((n,n),np.float32)
    np.maximum.at(img,tuple(idx[good].T),points[good,2])
    return img


def sample(points,n):
    """Evenly thin a raster-ordered point set, retaining every return if small."""
    if not len(points):
        return np.zeros((n,3),np.float32)
    return points[np.arange(n)*len(points)//n].astype(np.float32)


def pan_features(points):
    fit_bin = fit(points)
    center,radius = fit_bin if fit_bin is not None else (np.array([.13,0.]),np.nan)
    img = raster(points,np.array([-.16,-.44]),np.array([.72,.88]),64)
    return img,sample(points,512),center,radius


def floor_features(points,goal):
    p = points-np.r_[goal,0.]
    roi = p[np.max(abs(p[:,:2]),axis=1)<.080]
    # Retain stacked returns. A projected payload must not erase a lower return.
    top = raster(roi,-.08,.16,40)
    low = np.full_like(top,np.inf)
    np.minimum.at(low,tuple(np.clip(((roi[:,:2]+.08)*250).astype(int),0,39).T),roi[:,2])
    low[~np.isfinite(low)] = 0
    return np.stack((top,low)),sample(roi,512)


def floor_compare(points,goal):
    """Reproduce the 17x17 missing-floor and raised-point subtests in isolation."""
    roi = points[np.linalg.norm(points[:,:2]-goal,axis=1)<.091]
    low = roi[abs(roi[:,2]-.004)<.0015]
    dist = cKDTree(low[:,:2]).query(FLOOR+goal)[0].max()*1000 if len(low) else np.inf
    raised = int(((roi[:,2]>.007)&(roi[:,2]<.052)).sum())
    return dist,raised


def floor_pair(t,r,refs,goal,seed):
    """A stationary cube above the requested drop and an optional smaller solid on the floor."""
    rng = np.random.default_rng([seed,170])
    d = copy(t.d)
    mj,m = t.mj,t.m
    payload = d.joint('block_free').qpos
    payload[:3] = np.r_[goal,rng.uniform(.085,.14)]
    side = rng.uniform(.008,.022)
    offset = rng.uniform(-.012,.012,2)
    small, = t.geoms['second_block']
    large, = t.geoms['block']
    old = m.geom_size[small].copy()
    clouds,raw = [],[]
    noise = rng.normal(0,.00015,(2,*refs[0].shape))
    try:
        m.geom_size[small] = side/2
        for occupied in (False,True):
            if occupied:
                d.joint('second_block_free').qpos[:3] = np.r_[goal+offset,.004+side/2]
            mj.mj_forward(m,d)
            pair = [take(t,r,copy(d),k) for k in range(2)]
            raw.append([v[0] for v in pair])
            clouds.append([cloud(v,refs[k],noise[k]) for k,v in enumerate(pair)])
            # Independent overlap query at the final pose, no command or time step.
            probe = copy(d)
            probe.joint('block_free').qpos[2] = .018
            mj.mj_forward(m,probe)
            hit = any({i,j}=={large,small} for i,j in probe.contact.geom)
            assert hit==occupied
    finally:
        m.geom_size[small] = old
    visible = [np.count_nonzero(raw[0][i]!=raw[1][i]) for i in range(2)]
    return clouds,visible,side,offset


def one(t,r,refs,seed):
    view = take(t,r,copy(t.d),0)
    noise = np.random.default_rng([seed,0,0,91]).normal(0,.00015,refs[0].shape)
    pts = cloud(view,refs[0],noise)
    image,xyz,goal,radius = pan_features(pts)
    gaps,hits = teacher(t)
    truth = t.d.body('round_bin').xpos[:2]
    floor,changed,side,offset = floor_pair(t,r,refs,goal,seed)
    image_f,points_f,metrics = [],[],[]
    for pair in floor:
        img,pc = zip(*(floor_features(p,goal) for p in pair))
        image_f.append(img)
        points_f.append(pc)
        metrics.append([floor_compare(pair[0],goal),floor_compare(np.vstack(pair),goal)])
    approx = swept(gap_mm(goal,PAN,0))
    return dict(seed=seed,pan_img=image,pan_pts=xyz,floor_img=image_f,floor_pts=points_f,
                q=t.d.qpos[t.qa].copy(),gap=swept(gaps),contact=swept(hits,np.any),
                center=truth.copy(),proposal=goal.copy(),radius=radius,
                curve=gaps.astype('f'),frame_contact=hits,approx=approx,
                changed=changed,size_mm=side*1000,offset=offset,baseline=metrics)


def worker(args):
    path,tag,first,last,shard = args
    z,_,_ = init(path/('rig_'+tag+str(shard)),ROOT/'.venv/so101-assets')
    import cv2
    cv2.setNumThreads(1)
    start = perf_counter()
    out = path/f'{tag}_{shard}'
    samples,log = [],[]
    with local_rig(z,False) as (t,r,_,_):
        t.configure(first,False)
        r.enable_depth_rendering()
        try:
            refs = [take(t,r,copy(t.d),k)[0] for k in range(2)]
            cursor = 6801000+shard*30000
            for slot in range(first,last,2):
                for repeat in range(15000 if tag=="near" else 10):
                    seed = slot+repeat*10000
                    if tag=='near':
                        seed = cursor
                        cursor += 2
                        if cursor>=6801000+(shard+1)*30000:
                            raise RuntimeError('near stream exhausted')
                    assert seed not in FINAL
                    row = initial(t,seed)
                    # Enrich only the training set using the generation coordinates.
                    # Keep the original initial-contact flag and each unused proposal.
                    keep = bool(row['accepted'])
                    if tag=='near':
                        dest = t.d.body('round_bin').xpos[:2]
                        keep = keep and np.linalg.norm(dest-[.0388353,0])<.170
                    log.append(dict(split=tag,slot=slot,used=int(keep),**row))
                    if not keep:
                        continue
                    samples.append(one(t,r,refs,seed))
                    break
                else:
                    raise RuntimeError('contact resampling exhausted')
                if len(samples)%200==0:
                    print(tag,shard,len(samples),round(perf_counter()-start,1),flush=True)
        finally:
            r.disable_depth_rendering()
    np.savez(out.with_suffix('.npz'),**{k:np.asarray([s[k] for s in samples]) for k in samples[0]})
    write(out.with_suffix('.csv'),log)
    return str(out)


def generate(path,tag,workers=3):
    path.mkdir(parents=True,exist_ok=True)
    if tag=='near' and workers!=3:
        raise ValueError('three disjoint near streams are registered')
    start,n = SPLITS[tag] if tag!='pilot' else (6401000,48)
    slots = (np.arange(workers+1)*n//workers)*2+start
    jobs = [(path,tag,int(a),int(b),i) for i,(a,b) in enumerate(zip(slots,slots[1:]))]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        files = list(pool.map(worker,jobs))
    ledger = [r for f in files for r in read(Path(f+'.csv'))]
    batches = [np.load(f+'.npz') for f in files]
    data = {k:np.concatenate([b[k] for b in batches]) for k in batches[0].files}
    for b in batches:
        b.close()
    assert len(set(data['seed']))==n and len(set(x['scene'] for x in ledger))==len(ledger)
    assert list(data['seed'])==[int(x['seed']) for x in ledger if int(x['used'])]
    assert not data['q'][:,0].any()
    assert all(np.isfinite(data[k]).all() for k in ('pan_img','pan_pts','floor_img','floor_pts'))
    np.savez(path/f'{tag}.npz',**data)
    write(path/f'{tag}.csv',ledger)
    print(tag,n,len(ledger),'saved',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('split',choices=[*SPLITS,'pilot'])
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    generate(args.folder.resolve(),args.split,args.workers)
