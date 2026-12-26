"""Tighten ambiguous per-geom AABB bounds using existing convex support maps, AFTER all decisions."""
from unittest.mock import patch
from phase109_evidence import mounts,read,table,Path,np,json
import phase109_refusals as audit
from phase09_pitch_yclear import body_support,interval
from phase09_carry_plan import gap

def detailed(t,pl,u):
    info=original(t,pl,u)
    ids=np.array([i for i in t.geoms[pl.bin.name] if t.m.geom_contype[i] or t.m.geom_conaffinity[i]])
    rot=t.d.geom_xmat[ids].reshape(-1,3,3)
    box=t.m.geom_aabb[ids]
    xyz=t.d.geom_xpos[ids]+np.einsum('ijk,ik->ij',rot,box[:,:3])
    half=np.einsum('ijk,ik->ij',abs(rot),box[:,3:])
    solids=[body_support(t,t.d,g) for g in ids]
    bounds=[]
    count=0
    ambiguous=0
    def sample(q):
        nonlocal count,ambiguous
        _,c,e,_=pl.boxes(q)
        req=np.full(len(c),pl.pad_margin)
        req[-1]=pl.payload_margin
        dist=gap(c,e,xyz,half)
        for i,j in zip(*np.where(dist<=req[:,None])):
            # Do not treat the forecast cube as robot geometry.
            if i==len(c)-1:
                ambiguous+=1
                continue
            p=pl.p
            a=body_support(p,p.d,pl.robot[i])
            b=solids[j]
            vec=c[i]-xyz[j]
            axis=vec/np.linalg.norm(vec)
            lower=axis@(a(-axis)-b(axis))
            if lower<=req[i]:
                lower,upper,_=interval(a,b,vec)
                if lower<=req[i]<upper: ambiguous+=1
                count+=1
            dist[i,j]=max(dist[i,j],lower)
        table=c[-1,2]-e[-1,2]
        bounds.append((min(dist.min(),table),min((dist-req[:,None]).min(),table-req[-1])))
    q=pl.state.q.copy()
    sample(q)
    for cmd in u:
        nxt=pl.state.q+(cmd-pl.state.ctrl)
        n=max(1,int(np.ceil(np.max(abs(nxt-q))/.008)))
        for j in range(1,n+1):
            sample(q+(nxt-q)*(j/n))
        q=nxt
    info.update(tight_gap_mm=1000*min(x[0] for x in bounds),
        tight_residual_mm=1000*min(x[1] for x in bounds),gjk=count,ambiguous=ambiguous)
    return info

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    pins,roots=mounts()
    audit.old.ledger.ROOT=Path('/kaggle/temp/episodes')
    base=roots['zo-proof']
    rec=next(r for r in read(base/'receipts.csv') if r['track']=='bin_4851002_C')
    items=json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']
    item=next(x for x in items if int(x['seed'])==4851002)
    original=audit.diagnose
    with patch.object(audit,'diagnose',detailed),audit.old.rig() as args:
        rows=audit.probe(args,item,rec,base)
        assert len(rows)==18 and all(x['reproduced'] for x in rows)
        table('tight.csv',rows)
