"""Frozen-pose ray attribution. This process issues no robot commands.

Only this offline evaluator sees ground truth and empty/isolated depth. The old
decision is final before additional diagnostics are run. All additional tests
are veto-only and keep the original five primary clouds.
"""
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from phase09_instances import Camera
import phase09_sight as view
import phase109_evidence as ev
import phase109_occlude as restore
from phase109_preprobe import check_case
from phase109_rayguard import HIGH, bank, check, second
from phase109_soloobstacle import BoxDepth, OFFSETS, SIZES


def offsets(seed):
    """Fresh, non-grid, paired stress tests. No selection by measurement."""
    rng = np.random.default_rng([seed,109,604])
    return [(x+float(dx),y+float(dy)) for (x,y),(dx,dy) in
            zip(OFFSETS,rng.uniform(-2,2,(len(OFFSETS),2)))]


def surfaces(t,reader,seed,index,prior,first,last):
    """Recover calibrated source rays and apply the exact capture noise stream."""
    samples = []
    keys = list(reader.depth)
    for k in range(first,last):
        key = keys[k] if len(keys)==13 else keys[k-5]
        z = reader.depth[key]
        uv = np.flatnonzero((reader.empty[key]-z).ravel()>.00005)
        if not len(uv):
            continue
        origin,R = np.array(key[:3]),np.array(key[3:]).reshape(3,3)
        cam = Camera(origin,R,float(t.m.cam_fovy[t.top]),z.shape)
        y,x = np.unravel_index(uv,z.shape)
        rays = cam.rays(np.c_[x,y])
        depth = z.ravel()[uv]
        noise = np.random.default_rng([seed,index,k,261]).normal(0,.00015,z.size)[uv]
        surface = origin+rays*depth[:,None]
        p = origin+rays*(depth+noise)[:,None]
        near = (np.linalg.norm(p[:,:2]-prior.center,axis=1)<.20)&(p[:,2]>0)&(p[:,2]<.16)
        samples.append(np.c_[np.full(len(x),k),x,y,surface[:,2],p,near])
    return np.vstack(samples) if samples else np.empty((0,8))


def attribution(samples,info,prior,bottom):
    """Separate ray geometry, height test, noise and fitted boundary. Metres internally."""
    center = np.array([info['x'],info['y']])
    fitted = replace(prior,center=center,yaw=info['yaw'],
                     inner=np.array([info['ox'],info['oy']])-.008)
    points = samples[:,4:7]
    near = samples[:,7].astype(bool)
    inside = near & (bank.scan.edge(points,fitted)>.009)
    z = points[:,2]
    room = inside & (z<info['rim_z']+.004)
    ideal = samples[:,3]-bottom
    dz = z-info['floor']
    high = room & (dz>.003)
    ideal_high = ideal>.003
    top = abs(ideal-.004)<.00001
    counts = dict(visible=len(z),top=int(top.sum()),ideal=int(ideal_high.sum()),
                  outside=int((~inside).sum()),above=int((inside & ~room).sum()),
                  low=int((room & (dz<=.003)).sum()),used=int(high.sum()),
                  lost=int((ideal_high & ~high).sum()),gained=int((~ideal_high & high).sum()),
                  # Descriptive counts only, never used by check or the controller.
                  over25=int((room & (dz>.0025)).sum()),over20=int((room & (dz>.002)).sum()),
                  primary=int((high & (samples[:,0]<5)).sum()),pooled=info['raised'])
    rows = [dict(camera=int(s[0]),u=int(s[1]),v=int(s[2]),truth_mm=h*1000,
                 sensed_mm=a*1000,floor_mm=1000*(info['floor']-bottom),in_roi=int(m),
                 inside=int(i),used=int(v)) for s,h,a,m,i,v in zip(samples,ideal,dz,near,inside,high)]
    return counts,rows


def score(clouds,prior,extra):
    result = check(clouds,prior,extra)
    return dict(allow=int(result['guard']=='clear'),**result)


def add(row,prefix,fields):
    row.update({prefix+'_'+k:v for k,v in fields.items()})


def evaluate(t,lo,hi,seed,prior,case,detail):
    subset,x,y,w,h = case
    box = (x,y,w,h)
    row = dict(subset=subset,**check_case(t,lo,seed,prior,box))
    clear = bool(row['combined'])
    row.update(repeat=0,fine=0,minus=0,plus=0,examined=int(clear))
    stress = subset in ('stress','jitter')
    if not clear and not stress:
        return row
    # First or retry selected by the original guard, never selected by a label.
    index = 2 if row['stage']=='first' else 12
    primary = view.crop(t,lo,seed,index,prior.center)
    old = bank.capture(t,lo,seed,index,prior.center)
    hi.select(*box)
    new = second(t,hi,seed,index,prior)
    assert len(lo.depth)==13 and len(hi.depth)==8
    row.update(n_low=len(lo.depth),n_high=len(hi.depth),error=max(lo.error,hi.error))
    if clear:
        # Match camera count, view poses and noise law. No merging two noisy
        # samples from the same pixel to satisfy the two-point rule.
        repeat = second(t,lo,seed,index,prior)
        for name,aux in [('repeat',repeat),('fine',new),
                         ('minus',[p-[0,0,.0005] for p in new]),
                         ('plus',[p+[0,0,.0005] for p in new])]:
            verdict = score(primary,prior,aux)
            row[name] = verdict.pop('allow')
            add(row,name,verdict)
    if not stress:
        return row
    # These paired geometric diagnostics also run on previously rejected
    # obstacles. They cannot change a policy decision.
    base = surfaces(t,lo,seed,index,prior,0,5)
    for name,reader,stream,aux in [('lo',lo,index,old),('hi',hi,index+100,new)]:
        extra = surfaces(t,reader,seed,stream,prior,5,13)
        info,_ = bank.scan.measure(primary+aux,prior)
        counts,points = attribution(np.vstack([base,extra]),info,prior,lo.origin[2])
        assert counts['visible']==len(base)+sum(list(reader.count.values())[-8:])
        assert counts['used']<=counts['pooled']
        if clear:
            assert counts['pooled']==(row['pooled'] if name=='lo' else row['fine_pooled'])
            detail.extend(dict(seed=seed,subset=subset,x_mm=x,y_mm=y,level=name,**p) for p in points)
        add(row,name,counts)
    return row


def probe(t,r,seed,prior,targeted,high,fresh,detail):
    state,clock = t.d.qpos.copy(),t.d.time
    anchor = t.d.body('round_bin').xpos.copy()+[0.,0.,.004]
    lo,hi = BoxDepth(t,r,anchor),BoxDepth(t,high,anchor)
    cases = [('empty',0,0,0,0)]
    cases.extend(('stress',x,y,2,4) for x,y in OFFSETS)
    if fresh:
        cases.extend(('jitter',x,y,2,4) for x,y in offsets(seed))
        for name,locations,sizes in [('standard',OFFSETS,SIZES),('targeted',targeted,SIZES[1:])]:
            cases.extend((name,x,y,w,h) for w,h in sizes for x,y in locations)
    rows = []
    for case in cases:
        _,x,y,w,h = case
        assert np.linalg.norm(np.abs([x,y])+w/2)<101
        row = evaluate(t,lo,hi,seed,prior,case,detail)
        rows.append(row)
    # Restore's alias is for the baseline decision, which generated this tape.
    assert rows[0]['single']==rows[0]['combined']==1
    # Measure on live renderers without caches, separate from diagnostic overhead.
    index = 2 if rows[0]['stage']=='first' else 12
    primary = view.crop(t,r,seed,index,prior.center)
    for name,renderer in ([('repeat',r),('fine',high)][::1 if seed%4==0 else -1]):
        tic = perf_counter()
        verdict = score(primary,prior,second(t,renderer,seed,index,prior))
        rows[0][name+'_ms'] = 1000*(perf_counter()-tic)
        assert verdict['allow']==rows[0][name]
    assert t.d.time==clock and np.array_equal(state,t.d.qpos)
    return rows


def worker(args):
    jobs,fresh = args
    details = []
    with restore.rig() as (t,r,_,_),t.mj.Renderer(t.m,height=HIGH[0],width=HIGH[1]) as high:
        assert t.mj.__version__=='3.3.7' and (r.height,r.width)==(192,256)
        def run(*a,**kw):
            return probe(*a,**kw,high=high,fresh=fresh,detail=details)
        with patch.object(restore,'probe',run):
            return [restore.replay(t,r,job) for job in jobs],details


def main():
    ev.mounts()
    parents = json.loads(Path('parents.json').read_bytes())
    fresh = 'raybase' in parents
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
                jobs.append((row,rec,history,root))
    assert len(jobs)==len({x[0]['seed'] for x in jobs})>0
    ev.save('probe.json',dict(parents=parents,cases=[j[0]['seed'] for j in jobs],
           source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        done = pool.map(worker,[(jobs[i::3],fresh) for i in range(3)])
    results = sum((x for x,_ in done),[])
    for _,rows in results:
        del rows[0]['single']
    ev.table('restored.csv',[x for x,_ in results])
    ev.table('cases.csv',[r for _,rows in results for r in rows])
    rays = sum((x for _,x in done),[])
    if rays:
        ev.table('rays.csv',rays)
    else:
        (ev.OUT/'rays.csv').write_text('seed,subset,x_mm,y_mm,level,camera,u,v,truth_mm,sensed_mm,floor_mm,in_roi,inside,used\n')


if __name__=='__main__':
    main()
