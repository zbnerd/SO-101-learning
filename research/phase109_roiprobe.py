"""Frozen, command-free comparison of full-frame, subrectangle and tiled depth."""
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import phase09_sight as view
import phase109_evidence as ev
import phase109_occlude as restore
from phase109_soloobstacle import BoxDepth,OFFSETS,SIZES
from phase109_preprobe import check_case
from phase109_rayprobe import offsets
from phase109_rayguard import second,check
import phase109_roi as roi

EDGE = [(x,y) for x in (-62,62) for y in (-62,62)]+[(-88,0),(88,0),(0,88),(0,-88)]


def cases(seed,group,targeted):
    points = [('empty',0,0,0,0)]
    points.extend(('stress',x,y,2,4) for x,y in OFFSETS)
    if group in ('raybase','roibase'):
        points.extend(('jitter',x,y,2,4) for x,y in offsets(seed))
    if group=='roibase':
        points.extend(('edge',x,y,2,4) for x,y in EDGE)
        for name,locations,sizes in [('standard',OFFSETS,SIZES),('targeted',targeted,SIZES[1:])]:
            points.extend((name,x,y,w,h) for w,h in sizes for x,y in locations)
    return points


def add_box(t,r,box):
    if box is None:
        return
    sc,mj = r.scene,t.mj
    assert sc.ngeom<sc.maxgeom
    mj.mjv_initGeom(sc.geoms[sc.ngeom],mj.mjtGeom.mjGEOM_BOX,*box,
                    np.eye(3).ravel(),np.array([.9,.2,.12,1.],np.float32))
    sc.geoms[sc.ngeom].segid = sc.ngeom
    sc.ngeom += 1


def compare(t,r,high,seed,index,b,primary,case,rows):
    subset,x,y,w,h = case
    high.select(x,y,w,h)
    reference = second(t,high,seed,index,b)
    assert len(high.depth)==8
    depths = list(high.depth.values())
    tiled = []
    side = 1 if b.center[1]>=0 else -1
    def render(k,bounds):
        add_box(t,r,high.box)
        a,c,u,v = bounds
        ref = depths[k-5][c:v,a:u]
        part = roi.read(t,r,bounds)
        tile = roi.read(t,r,bounds,True)
        assert np.array_equal(part,ref)
        diff = abs(tile-ref)
        angle = roi.bank.ANGLES[k-5]
        origin,R = roi.bank.pose(angle,side)
        fovy = float(t.m.cam_fovy[t.top])
        p = roi.project(origin,R,fovy,bounds,tile,seed,index,k)
        tiled.append(p[roi.useful(p,b)])
        rows.append(dict(seed=seed,subset=subset,x_mm=x,y_mm=y,angle=angle,
            left=a,top=c,right=u,bottom=v,pixels=ref.size,depth_delta_m=float(abs(ref-part).max()),
            tile_delta_m=float(diff.max()),tile_changed=int(np.count_nonzero(diff)),
            tile_over_50um=int((diff>.00005).sum()),tile_points=len(tiled[-1])))
        return part
    selected,n = roi.capture(t,r,seed,index,b,render)
    for log,old,new in zip(rows[-8:],reference,selected):
        relevant = old[roi.useful(old,b)]
        assert relevant.shape==new.shape
        delta = float(np.max(abs(relevant-new),initial=0))
        assert delta<1e-12
        log.update(original=len(old),needed=len(relevant),kept=len(new),delta_m=delta)
    result = dict(pixels=n,hi_error_m=high.error)
    decisions = []
    for method,extra in [('full',reference),('roi',selected),('tile',tiled)]:
        info = check(primary,b,extra)
        decisions.append(info)
        merged,_ = roi.bank.scan.measure(primary+extra,b)
        result.update({method+'_'+k:v for k,v in info.items()})
        result[method+'_raised'] = merged.get('raised')
        result[method+'_rim'] = merged['rim']
    assert decisions[0]==decisions[1]
    assert result['full_raised']==result['roi_raised'] and result['full_rim']==result['roi_rim']
    return result


def timed(t,r,full,seed,index,b,primary):
    # Counterbalance order across three passes. Both contexts already exist.
    rows = []
    for rep in range(3):
        order = np.roll(['full','roi','tile'],(seed//2+rep)%3)
        for i,method in enumerate(order):
            tic = perf_counter()
            if method=='full':
                extra = second(t,full,seed,index,b)
                n = 8*roi.W*roi.H
            elif method=='tile':
                extra,n = roi.capture(t,r,seed,index,b,lambda k,rect:roi.read(t,r,rect,True))
            else:
                extra,n = roi.capture(t,r,seed,index,b)
            stamp = perf_counter()
            answer = check(primary,b,extra)
            end = perf_counter()
            rows.append(dict(seed=seed,rep=rep,position=i,method=method,pixels=n,
                    points=sum(map(len,extra)),guard=answer['guard'],
                    capture_ms=1000*(stamp-tic),check_ms=1000*(end-stamp),ms=1000*(end-tic)))
    return rows


def probe(t,r,seed,prior,targeted,full,group,views,times):
    state,clock = t.d.qpos.copy(),t.d.time
    anchor = t.d.body('round_bin').xpos.copy()+[0.,0.,.004]
    low,high = BoxDepth(t,r,anchor),BoxDepth(t,full,anchor)
    rows = []
    for case in cases(seed,group,targeted):
        subset,x,y,w,h = case
        assert np.linalg.norm(np.abs([x,y])+w/2)<101
        base = check_case(t,low,seed,prior,case[1:])
        fired = base['combined']
        diagnostic = int(not fired and subset=='edge')
        row = dict(parent=group,seed=seed,subset=subset,x_mm=x,y_mm=y,width=w,height=h,
                stage=base['stage'],combined=fired,diagnostic=diagnostic,commands=0,
                first_mm=base['first_mm'],last_mm=base['last_mm'],lo_error_m=base.get('z_error_m',0))
        if fired or diagnostic:
            index = 2 if base['stage']=='first' else 12
            primary = view.crop(t,low,seed,index,prior.center)
            row.update(compare(t,r,high,seed,index,prior,primary,case,views))
            if subset=='empty':
                times.extend(timed(t,r,full,seed,index,prior,primary))
        for method in ('full','roi','tile'):
            row[method] = int(fired and row[method+'_guard']=='clear')
        rows.append(row)
    assert rows[0]['combined']==1
    rows[0]['single'] = rows[0]['full']
    assert t.d.time==clock and np.array_equal(state,t.d.qpos)
    return rows


def worker(jobs):
    outputs,views,times = [],[],[]
    with restore.rig() as (t,r,_,_), t.mj.Renderer(t.m,height=roi.H,width=roi.W) as full:
        assert t.mj.__version__=='3.3.7' and (r.height,r.width)==(192,256)
        for group,job in jobs:
            def run(*a,**kw):
                return probe(*a,**kw,full=full,group=group,views=views,times=times)
            with patch.object(restore,'probe',run):
                outputs.append(restore.replay(t,r,job))
    return outputs,views,times


def main():
    ev.mounts()
    parents = json.loads(Path('parents.json').read_bytes())
    jobs = []
    for parent,files in parents.items():
        root, = [p.parent for p in ev.INPUT.rglob('receipts.csv')
                 if sha256(p.read_bytes()).hexdigest()==files['receipts.csv']]
        for name,h in files.items():
            ev.check(root/name,h)
        trials = ev.read(root/'trials.csv')
        receipts = ev.read(root/'receipts.csv')
        trace = ev.read(root/'sensing.csv')
        for row in trials:
            history = [x for x in trace if x['original']==row['original']]
            assert int(row['transfer'] or 0)==sum(x['kind']=='floor_prior' for x in history)
            if row['transfer']=='1':
                rec, = [x for x in receipts if x['original']==row['original']]
                jobs.append((parent,(row,rec,history,root)))
    assert len(jobs)==len({x[1][0]['seed'] for x in jobs})>0
    ev.save('probe.json',dict(parents=parents,cases=[j[0]['seed'] for _,j in jobs],
           source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        done = pool.map(worker,[jobs[i::3] for i in range(3)])
    results = sum((x for x,_,_ in done),[])
    for _,rows in results:
        del rows[0]['single']
    ev.table('restored.csv',[x for x,_ in results])
    ev.table('cases.csv',[r for _,rows in results for r in rows])
    ev.table('views.csv',sum((x for _,x,_ in done),[]))
    ev.table('times.csv',sum((x for _,_,x in done),[]))


if __name__=='__main__':
    main()
