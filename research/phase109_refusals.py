"""Post-hoc diagnostics of original C. Capture rejected paths inside estimate, never dispatch."""
from contextlib import ExitStack
from unittest.mock import patch
from phase109_evidence import *
from phase09_expert import wire
from phase09_expert_pack import unpack
from phase09_carry_plan import gap
from phase10_zone_control import Guided
import phase09_pitch_roll as old
import phase09_gates_chain as chain
from phase09_pitch_xcontrol import Envelope

def diagnose(t,pl,u):
    # Post-hoc channel. Per-geom AABBs conservatively bound the actual static bin geometry.
    ids=np.array([i for i in t.geoms[pl.bin.name] if t.m.geom_contype[i] or t.m.geom_conaffinity[i]])
    rot=t.d.geom_xmat[ids].reshape(-1,3,3)
    box=t.m.geom_aabb[ids]
    centers=t.d.geom_xpos[ids]+np.einsum('ijk,ik->ij',rot,box[:,:3])
    half=np.einsum('ijk,ik->ij',abs(rot),box[:,3:])
    checks=[]
    def sample(q,tm):
        tcp,c,e,alarm=pl.boxes(q)
        req=np.full(len(c),pl.pad_margin)
        req[-1]=pl.payload_margin
        original=gap(c,e,pl.centers,pl.sizes)[:,0]-req
        real=gap(c,e,centers,half)
        table=c[-1,2]-e[-1,2]
        j=original.argmin()
        link='payload' if j==len(c)-1 else pl.p.m.body(pl.p.m.geom_bodyid[pl.robot[j]]).name
        checks.append((min(original[j],table-req[-1]),tm,link,
                       min(real.min(),table),min((real-req[:,None]).min(),table-req[-1]),alarm))
    q=pl.state.q.copy()
    sample(q,0.)
    for i,cmd in enumerate(u):
        nextq=pl.state.q+(cmd-pl.state.ctrl)
        n=max(1,int(np.ceil(np.max(abs(nextq-q))/.008)))
        for j in range(1,n+1):
            sample(q+(nextq-q)*(j/n),(i+j/n)/30)
        q=nextq
    worst=min(checks[1:],key=lambda x:x[0])
    return dict(start_mm=1000*checks[0][0],goal_mm=1000*checks[-1][0],min_mm=1000*worst[0],
        min_s=worst[1],link=worst[2],obstacle=pl.bin.name,steps=len(checks)-1,
        geom_lower_mm=1000*min(x[3] for x in checks),geom_residual_lower_mm=1000*min(x[4] for x in checks),
        self_contacts=max(x[5] for x in checks),pad_mm=1000*pl.pad_margin,payload_mm=1000*pl.payload_margin,
        assumed_side_mm=2000*pl.half[0],bin_uncertainty_mm=1000*pl.bin.uncertainty)

def probe(args,item,rec,base):
    t=args[0]
    seed=item['seed']
    archive=base/rec['path']
    check(archive/'index.json',rec['index'])
    check(archive/'payload.zst',rec['payload'])
    data=dict(unpack(archive))
    assert sha256(data['manifest.json']).hexdigest()==rec['manifest']
    events=[json.loads(line) for line in data['plans.jsonl'].splitlines()]
    original=[x['data'] for x in events if x['kind']=='candidate' and x['data'].get('reason')=='carry_envelope']
    db=old.ledger.episode('look109',seed,item['scene'],item.get('split','test'),'C')
    a=Guided(*args,seed)
    a.configure('C')
    a.tape=old.ledger.Capture(t,a,db)
    snapshots=[]
    generate=Envelope.generate
    estimate=chain.estimate
    def trace(p,b,c,target,seq,plans):
        calls=[]
        def capture(pl,*args,**kwargs):
            res=generate(pl,*args,**kwargs)
            calls.append((pl,res[0],res[1]))
            return res
        with patch.object(Envelope,'generate',capture):
            reason=estimate(p,b,c,target,seq,plans)
        snapshots.append((a.sim,reason,np.vstack(plans) if plans else None,calls))
        return reason
    # Restrict this diagnostic to an observation trajectory, terminating at the first rank decision.
    rank=a.rank
    def stop_after_rank(*args,**kw):
        rank(*args,**kw)
        raise chain.Stop('audit_end')
    a.rank=stop_after_rank
    with old.record_routes(db),old.solvers(db),a.tape.observe(),ExitStack() as stack:
        a.hooks(stack)
        with patch.object(chain,'estimate',trace):
            old.measure(a,old.layout(item),item['group'],'C')
    assert set(a.tape.states)<={'LOOK'}
    rows=[]
    paths={}
    cache={}
    print('trace',rec['track'],len(snapshots),len(original),flush=True)
    for i,v in enumerate(original):
        stamp,why,prefix,calls=snapshots[i]
        matches=np.array_equal(prefix,data[v['motion']]['q'])
        for k,(pl,info,u) in enumerate(calls):
            orig=v['place_options'][k]
            key=v['motion'].split('/')[-1][:-4]+'_'+str(k)
            paths[key]=u
            h=sha256(u.tobytes()).hexdigest()
            ch=(h,pl.payload_margin,tuple(pl.bin.center),tuple(pl.local))
            if ch not in cache: cache[ch]=diagnose(t,pl,u)
            report=cache[ch]
            diff=abs(report['min_mm']-orig['path']['clear_mm'])
            exact=matches and why==v['reason'] and info['status']==orig['path']['status'] and diff<1e-7
            rows.append(dict(track=rec['track'],rank=i,offset_mm=round(1000*orig['offset']),sim_s=stamp,
                    original=orig['path']['status'],generated=info['status'],prefix_match=int(matches),
                    reproduced=int(exact),error_mm=diff,issued=0,sha=h,key=key,**report))
    np.savez_compressed(OUT/(rec['track']+'.npz'),**paths)
    return rows

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    pins,roots=mounts()
    old.ledger.ROOT=Path('/kaggle/temp/episodes')
    records=read(roots['zo-proof']/'receipts.csv')
    items=json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']
    rows=[]
    with old.rig() as args:
        for rec in records:
            if rec['track'] not in pins['tracks']: continue
            item=next(x for x in items if str(x['seed'])==rec['track'].split('_')[1])
            rows+=probe(args,item,rec,roots['zo-proof'])
            table('diagnosis.csv',rows)
    assert len(rows)==234
    print('matching offsets',sum(r['reproduced'] for r in rows),flush=True)
