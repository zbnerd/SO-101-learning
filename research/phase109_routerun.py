"""Verify all paths and run all policy choices and unresolved upper bounds from identical starts."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from phase109_routebank import OUT,PRIVATE,setup,schedule,station,prepare,inputs,write
from phase109_budget import candidates


def digest(*arrays):
    return sha256(np.concatenate([np.ravel(v).astype('<f8') for v in arrays]).tobytes()).hexdigest()


def execute(paths,a,t,r,pl,u):
    import phase109_precheck as pre
    import phase109_roi as roi
    logged=[]
    branch=paths.clone(a,t,r)
    branch.observed(bin=pl.bin)
    branch.record=lambda k,**values:logged.append((k,values))
    tic=perf_counter()
    with ExitStack() as stack:
        pre.attach(branch,stack)
        roi.attach(branch,stack)
        result=paths.finish(branch,pl,u,paths.parts(a.seed,'round_bin'))
    audit=branch.tape.audit.rows
    result.update(physical_ms=1000*(perf_counter()-tic),seated60=int(len(audit)>=60 and all(v['seated'] for v in audit[-60:])),
                  home15=int(len(audit)>=15 and all(v['home'] for v in audit[-15:])))
    for key in ('collision','unexpected','drop','fresh','lower','opened'):
        result[key]=int(branch.rec.get(key,0) or 0)
    for k,v in logged:
        if k in ('precheck','roi_guard'):
            result[k]=v['guard']
            result[k+'_mm']=max(v.get('pooled_mm') or 0,v.get('locked_mm') or 0)
    if result['fresh']:
        assert all(result[k]=='clear' and result[k+'_mm']<=4.5 for k in ('precheck','roi_guard'))
    assert not result['strict'] or result['complete'] and result['seated60'] and result['home15']
    assert result['steps']<=18000
    tcp=np.array([[f['x'],f['y'],f['z']] for f in branch.tape.frames if f['fsm']=='TRANSPORT'])
    if len(tcp):
        cross=tcp[np.argmin(abs(tcp[:,1]-paths.Y))]
        result.update(measured_x=cross[0],measured_z=cross[2])
    return result


def learned(paths,pl,goal,scene,models):
    from phase109_routefit import predict
    out,cmd=[],{}
    obs=inputs(pl,goal,scene['wall'])
    for mode,net in models.items():
        tic=perf_counter()
        raw=net if mode=='kmeans' else predict(net,mode,obs,scene['seed'])
        values=candidates(raw,mode,32)
        gen_ms=1000*(perf_counter()-tic)
        for i,v in enumerate(values):
            name=f'{mode}{i:02d}'
            tic=perf_counter()
            row,u=paths.check(pl,name,[np.r_[v,pl.state.q[5]],goal],goal,scene['case'])
            row.update(ms=1000*(perf_counter()-tic),gen_ms=gen_ms,model=mode,rank=i)
            if u is not None:
                cmd[name]=u
            out.append(row)
    return out,cmd


def evaluate(paths,state,scene,models):
    a=state[0]
    case=scene['case']
    label='learned' if models else 'classic'
    output=PRIVATE/f'{label}-{case}.csv'
    with prepare(paths,state,scene) as (context,why):
        if not context:
            write(output,[dict(case=case,reason=why,valid=0,name='unavailable')])
            return
        t,r,pl,goal=context
        start=digest(t.d.qpos,t.d.qvel,t.d.ctrl,t.d.qacc_warmstart,t.m.body_pos,pl.state.q,goal)
        if models:
            proposals,commands=learned(paths,pl,goal,scene,models)
        else:
            proposals,commands=paths.propose(pl,case,scene['seed'])
        from phase109_routeselect import required
        selected=required(proposals) if models else set(commands)
        solved=set()
        results={}
        rows=[]
        for q in proposals:
            name=q['name']
            row={k:v for k,v in q.items() if k not in ('tcp','q30','knots','rates','cross')}
            row.update(case=case,parent=scene['parent'],seed=scene['seed'],start=start,model=q.get('model',name),
                       rank=q.get('rank',0),gen_ms=q.get('gen_ms',0),executed=0)
            if len(q.get('knots',[]))>1:
                row.update({f'q{i}':v for i,v in enumerate(q['knots'][0][:5])})
            if name in commands:
                u=commands[name]
                sig=digest(u)
                row.update(command=sig,selected=int(name in selected))
                # Only skip an unchosen path after an earlier strict success of this
                # method has already established the binary ceiling for all later K.
                if sig in results:
                    row.update(duplicate=results[sig][0])
                elif name in selected or row['model'] not in solved:
                    results[sig]=name,execute(paths,a,t,r,pl,u)
                    row['executed']=1
                else:
                    row.update(unrun='not_selected_ceiling_known')
                if sig in results:
                    row.update(results[sig][1])
                    if row['strict']:
                        solved.add(row['model'])
                assert digest(t.d.qpos,t.d.qvel,t.d.ctrl,t.d.qacc_warmstart,t.m.body_pos,pl.state.q,goal)==start
            rows.append(row)
            write(output,rows)
        print(case,label,len(rows),len(results),sum(x[1]['strict'] for x in results.values()),flush=True)


def run(index,mode):
    models={}
    if mode=='learned':
        from phase109_routefit import MODELS,load,torch
        torch.set_num_threads(1)
        models={m:load(m) for m in MODELS}
        models['kmeans']=np.array(json.loads((OUT/'centers.json').read_bytes()))
    scenes=[x for x in schedule() if x['split']=='development' and x['parent']==6230000+index*100]
    assert len(scenes)==3 and mode in ('learned','classic')
    with setup(PRIVATE/f'{mode}{index}') as (paths,args),station(paths,args,scenes) as state:
        for scene in scenes:
            evaluate(paths,state,scene,models)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
