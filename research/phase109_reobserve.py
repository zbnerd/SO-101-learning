"""Score offline replays only. Join to a supervised rollout iff parent and every encoder agree."""
from collections import defaultdict
from copy import copy
from unittest.mock import patch
from phase109_evidence import mounts,read,save,table,check,sha256,Path,np,json

def replay(t,u):
    q=[]
    for cmd in u:
        prev=t.d.ctrl[t.ua].copy()
        for j in range(1,21):
            t.d.ctrl[t.ua]=prev+(cmd-prev)*(j/20)
            t.mj.mj_step(t.m,t.d)
            q.append(t.d.qpos[t.qa].copy())
        t.mj.mj_forward(t.m,t.d)
    if t.d.warning.number.any() or not np.isfinite(q).all(): raise ValueError('simulation')
    return np.array(q)

def score(i):
    import phase10_zone_roll as z
    from phase10_aff_views import inspect
    from phase10_aff_capture import verdict
    import torch
    torch.set_num_threads(1)
    bank=Path('bank.txt').read_text()
    root=Path(bank)
    scenes={int(r['seed']):r for r in read(root/'scenes.csv')}
    approved=defaultdict(list)
    for r in read(root/'choices.csv'):
        if r['mode']=='original' and r['split'] in ('train','validation') and r['eligible']=='1':
            assert r['gate']=='clear' and r['supervisor']=='dry_pass' and r['before'] not in z.VETO
            approved[int(r['seed'])].append(r)
    jobs=[r for r in z.DATA['jobs']['zo-bank'] if r['split'] in ('train','validation')]
    assert len(jobs)==600
    outputs=[]
    with z.rig() as (t,renderer,p,model):
        for index,rec in enumerate(jobs[i::3]):
            s=rec['seed']
            scene=z.fixture(t,rec)
            parent=sha256(z.state(t).tobytes()).hexdigest()
            assert parent==scenes[s]['parent']
            f=root/'zone'/str(s)/'sensor.npz'
            check(f,scenes[s]['sensor'])
            with np.load(f,allow_pickle=False) as sensor:
                assert np.array_equal(sensor['restore'],z.state(t))
                for item in approved[s]:
                    action=item['action']
                    u=sensor['plan_'+action]
                    assert np.array_equal(u[-1],json.loads(item['q_end']))
                    with patch.object(t,'d',copy(t.d)):
                        q=replay(t,u)
                        packet,info=z.view.observe(t,renderer,s,11)
                        cloud,n=z.view.points(packet)
                        out=inspect(t,renderer,model,s,{'top':(packet,info,cloud,n,0.)},'top',info[1])
                        grade=verdict(out,scene,'base')
                        row=dict(seed=s,action=action,reason=out['reason'],parent=parent,
                            steps=len(q),qsha=sha256(q.tobytes()).hexdigest(),
                            cmd_sha=sha256(u.tobytes()).hexdigest(),**grade)
                        if item['issued']=='1':
                            row['same_old']=int(int(item['success'])==grade['success'] and item['reason']==out['reason'])
                        outputs.append(row)
            assert sha256(z.state(t).tobytes()).hexdigest()==parent
            if index%20==0: print('shadow',i,index,len(outputs),flush=True)
    return outputs

if __name__=='__main__':
    import multiprocessing as mp
    pins,roots=mounts()
    Path('bank.txt').write_text(str(roots['zo-bank']))
    with mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(score,range(3)),[])
    assert len(rows)==3337
    table('reobserved.csv',rows)
    save('reobserved.json',dict(replayed=len(rows),same_old=sum(x.get('same_old',0) for x in rows)))
