"""Post-freeze visual ablations, paired episode bootstrap, and local path previews."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from phase110_rgbpath import PathNet, generate
from phase110_clips import OUT
from phase109_recovery_score import write
from phase110_layouts import read,digest


def ci(a,b,episode):
    # Resample whole demonstrations, preserving the paired windows of each.
    first,second=a.mean((1,2)),b.mean((1,2))
    sums=np.array([[first[episode==s].sum(),second[episode==s].sum(),(episode==s).sum()]
                   for s in np.unique(episode)],dtype=float)
    i=np.random.default_rng(110).integers(len(sums),size=(10000,len(sums)))
    p,q,n=sums[i].sum(1).T
    gain=(p-q)/n
    return dict(before=first.mean(),after=second.mean(),delta=first.mean()-second.mean(),
        gain_pct=100*(1-second.mean()/first.mean()),low=np.quantile(gain,.025),high=np.quantile(gain,.975),
        improved=int((sums[:,0]>sums[:,1]).sum()),episodes=len(sums))


def main(root):
    torch.set_num_threads(1)
    config=json.loads((OUT/'rgb_design.json').read_text())
    with np.load(root/'clips.npz') as f:
        ix=np.isin(f['episode'],config['cohorts']['held'])
        q=torch.from_numpy(f['q'][ix])
        images=torch.from_numpy(f['rgb'][ix])
        label=torch.from_numpy(f['y'][ix])
        ep=f['episode'][ix]
    order=np.arange(len(ep))
    for code in np.unique(ep):
        pos=np.flatnonzero(ep==code)
        assert len(pos)>1
        order[pos]=np.roll(pos,len(pos)//2)
    assert (ep==ep[order]).all() and np.all(order!=np.arange(len(ep)))
    predictions={}
    for key in ('state','rgb'):
        with np.load(root/f'example_{key}.npz') as f:
            assert np.array_equal(f['episode'],ep) and np.array_equal(f['target'],label.numpy())
            predictions[key]=f['output']
    nets=[]
    for row in read(OUT/'rgb_checkpoints.csv'):
        if row['method']=='rgb' and float(row['size'])==1.:
            assert digest(root/row['name'])==row['sha256']
            state=torch.load(root/row['name'],map_location='cpu',weights_only=True)
            net=PathNet(True)
            net.load_state_dict(state['weights'])
            nets.append((net.eval(),state['stats']))
    for key,which in [('repeat',[]),('shift_top',[0]),('shift_wrist',[1]),('shift_both',[0,1])]:
        z=images.clone()
        for k in which:
            z[:,k]=images[order,k]
        with torch.inference_mode():
            out=torch.stack([torch.cat([generate(m,s,x,c) for x,c in zip(q.split(256),z.split(256))])
                             for m,s in nets]).mean(0).numpy()
        if key=='repeat':
            assert np.array_equal(predictions['rgb'],out)
        else:
            predictions[key]=out
    errors={k:abs(v-label.numpy()) for k,v in predictions.items()}
    results=[dict(first='state',second='rgb',**ci(errors['state'],errors['rgb'],ep))]
    for k in ('shift_top','shift_wrist','shift_both'):
        results.append(dict(first=k,second='rgb',**ci(errors[k],errors['rgb'],ep)))
    write(OUT/'rgb_pair_effect.csv',results)
    rows=[]
    for key in ('rgb','state'):
        for j in range(6):
            for i in (0,9,19,29):
                rows.append(dict(model=key,axis=j,frame=i+1,mae=errors[key][:,i,j].mean()))
    write(OUT/'rgb_axes.csv',rows)
    print(results)


if __name__=='__main__':
    main(Path(sys.argv[1]))
