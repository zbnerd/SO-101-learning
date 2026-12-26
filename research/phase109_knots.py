"""10.8-B frozen weights and archived 600 Hz measurements. No fitting."""
from copy import copy
from unittest.mock import patch
from phase109_evidence import *
from phase109_reobserve import replay
import torch
import phase10_zone_roll as z
from phase10_zone_route import Knots,SCALE
from phase09_pinch import ramp

def reconstruct(q,u):
    delta=u[-1]-q
    planned=q+np.r_[ramp(len(u)-7),np.ones(7)][:,None]*delta
    assert np.max(abs(planned-u))<1e-12
    prev=np.vstack([q,planned[:-1]])
    return (prev[:,None,:]+(planned-prev)[:,None,:]*(np.arange(1,21)/20)[None,:,None]).reshape(-1,6)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pins,roots=mounts()
    root=roots['zo-bank']
    path,=INPUT.rglob('spatial.pt')
    check(path,pins['route_sha'])
    weights=torch.load(path,map_location='cpu',weights_only=True)['weights']
    net=Knots('residual')
    net.load_state_dict(weights['route_residual'],strict=True)
    net.eval()
    items={int(r['seed']):r for r in z.DATA['jobs']['zo-bank']}
    scenes={int(r['seed']):r for r in read(root/'scenes.csv')}
    rows=[]
    phase=np.array([.25,.5,.75])
    alpha=(10*phase**3-15*phase**4+6*phase**5)[:,None]
    with z.rig() as (t,r,p,model):
        for rec in read(root/'choices.csv'):
            if rec['mode']!='original' or rec['split']!='validation' or rec['success']!='1': continue
            s=int(rec['seed'])
            name=rec['action']
            f=root/f'turn-{s}-{name}.npz'
            check(f,rec['sha'])
            f0=root/'zone'/str(s)/'sensor.npz'
            check(f0,scenes[s]['sensor'])
            with np.load(f,allow_pickle=False) as saved,np.load(f0,allow_pickle=False) as sensor:
                q=saved['q']
                u=sensor['plan_'+name]
                assert np.array_equal(u,saved['commands'].reshape(-1,6))
                z.fixture(t,items[s])
                assert np.array_equal(z.state(t),sensor['restore'])
                start=sensor['features'][:5]
                ctrl=t.d.ctrl[t.ua].copy()
                delta=u[-1,:5]-ctrl[:5]
                assert np.array_equal(ctrl[:5],sensor['robot'][12:17])
                with patch.object(t,'d',copy(t.d)):
                    servo=replay(t,u)
                ticks=np.ceil(len(q)*phase).astype(int)-1
                actual=q[ticks,:5]-start
                d=torch.tensor(delta[None],dtype=torch.float32)/torch.tensor(SCALE)
                x=torch.tensor(sensor['features'][None],dtype=torch.float32)
                y=net(x,d,None).numpy().reshape(3,5)*SCALE
                outputs=dict(quintic=alpha*delta,hold7=reconstruct(ctrl,u)[ticks,:5]-start,
                             servo=servo[ticks,:5]-start,residual=y)
                for method,pred in outputs.items():
                    error=pred-actual
                    rows.append(dict(seed=s,action=name,method=method,steps=len(q),
                        q_match=int(np.array_equal(q,servo)),rmse_rad=np.sqrt(np.mean(error**2)),
                        max_rad=abs(error).max(),**{f'axis{j}':a for j,a in enumerate(np.sqrt(np.mean(error**2,0)))}))
    assert len(rows)==308
    table('knots.csv',rows)
if __name__=='__main__': main()
