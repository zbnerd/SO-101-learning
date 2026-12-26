"""Post-hoc observation at exact final render poses from supervised 600 Hz branches."""
from copy import copy
from unittest.mock import patch
from phase109_evidence import *

def score(i):
    import torch
    import phase10_zone_roll as z
    from phase10_aff_capture import verdict
    from phase10_aff_views import inspect
    torch.set_num_threads(1)
    bank=Path(Path('bank.txt').read_text())
    scenes={int(r['seed']):r for r in read(bank/'scenes.csv')}
    jobs={r['seed']:r for r in z.DATA['jobs']['zo-bank'] if r['split'] in ('train','validation')}
    out=[]
    poses=np.load('poses.npz',allow_pickle=False)
    with z.rig() as (t,r,p,model):
        for k,s in enumerate(sorted(jobs)[i::3]):
            scene=z.fixture(t,jobs[s])
            parent=sha256(z.state(t).tobytes()).hexdigest()
            assert parent==scenes[s]['parent']
            indices=np.flatnonzero(poses['seed']==s)
            for n in indices:
                with patch.object(t,'d',copy(t.d)):
                    # Only the renderer consumes the simulated scene. No object labels go to inspect.
                    state=poses['pose'][n]
                    t.d.time=state[0]
                    t.d.qpos[:]=state[1:]
                    t.mj.mj_forward(t.m,t.d)
                    pkt,info=z.view.observe(t,r,s,11)
                    cloud,m=z.view.points(pkt)
                    observed=inspect(t,r,model,s,{'top':(pkt,info,cloud,m,0.)},'top',info[1])
                    out.append(dict(seed=s,action=str(poses['action'][n]),parent=parent,
                             pose_sha=sha256(state.tobytes()).hexdigest(),reason=observed['reason'],
                             **verdict(observed,scene,'base')))
            if k%25==0: print('endpoints',i,k,len(out),flush=True)
    return out

if __name__=='__main__':
    import multiprocessing as mp
    pins,roots=mounts()
    Path('bank.txt').write_text(str(roots['zo-bank']))
    with mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(score,range(3)),[])
    assert len(rows)==len(np.load('poses.npz')['seed'])
    table('endpoints.csv',rows)
