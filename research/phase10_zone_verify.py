"""Read-only Kaggle CPU audit of user-saved DDP checkpoints. No training or robot API."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import csv
import json

import torch
from phase10_zone_net import Proposal


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p,records):
    with p.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


@torch.no_grad()
def verify(cfg):
    start=perf_counter()
    torch.set_num_threads(2)
    root=Path('/kaggle/input')
    out=Path('/kaggle/working')
    progress,=[p for p in root.rglob('dual.json') if digest(p)==cfg['progress']]
    parent=progress.parent
    file,=[p for p in root.rglob('training.pt') if digest(p)==cfg['training']]
    d=torch.load(file,map_location='cpu',weights_only=True)
    vi=((d['y'][:,1]==1)&d['valid'][d['parent']]).nonzero().flatten()
    ix=d['parent'][vi]
    assert len(vi)==77 and not d['train'][ix].any()
    # One shared proposal set per scene, compared only with observed successful endpoints.
    scenes,reverse=ix.unique(sorted=True,return_inverse=True)
    features=[d[k][scenes] for k in ('sensor','base','blank','xyz')]
    truth=d['action'][vi,:5]
    curves=[]
    snapshots=[]
    scores=[]
    for job in cfg['jobs']:
        name=job['name']
        model=Proposal(job['kind']).eval()
        prev=[]
        for version in (0,1):
            path=parent/(name+'-'+str(version)+'.pt')
            ck=torch.load(path,weights_only=True,map_location='cpu')
            assert ck['signature']==cfg['signature']
            model.load_state_dict(ck['model'],strict=True)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            epochs=29+version
            assert len(ck['history'])==ck['epoch']==epochs
            assert ck['history'][:len(prev)]==prev
            prev=ck['history']
            assert len(ck['rng'])==2
            assert all(len(pair)==2 and all(a.numel()>0 for a in pair) for pair in ck['rng'])
            assert not torch.equal(ck['rng'][0][1],ck['rng'][1][1])
            states=ck['optimizer']['state']
            assert states and {int(x['step']) for x in states.values()}=={2*epochs}
            assert all(torch.isfinite(x[k]).all() for x in states.values() for k in ('exp_avg','exp_avg_sq'))
            for i,m in enumerate(prev):
                assert m['config']==name and m['epoch']==i+1 and m['done']==len(curves)+i+1
                assert 0<m['average_peak_mib'] and torch.isfinite(torch.tensor([m['loss'],m['validation']])).all()
            snapshots.append(dict(name=name,epoch=epochs,sha=digest(path),size=path.stat().st_size,
                optimizer_step=2*epochs,rank_states=len(ck['rng']),peak_mib=prev[-1]['average_peak_mib']))
        curves.extend(prev)
        for trial in (31,32,33,34,35):
            proposal=model.draw(*features,32,torch.Generator().manual_seed(trial))
            assert torch.isfinite(proposal).all()
            for k in (4,8,16,32):
                options=proposal[:,:k]
                error=((options[reverse]-truth[:,None,:]).square().mean(-1).sqrt()).amin(-1)
                unique=[len(torch.unique((x*1000).round(),dim=0)) for x in options]
                scores.append(dict(name=name,draw=trial,k=k,positive_labels=len(vi),scenes=len(scenes),
                    mean_nearest_rmse_rad=error.mean().item(),median_nearest_rmse_rad=error.median().item(),
                    mean_unique=sum(unique)/len(unique),issued=0))
    assert curves[-1]==json.loads(progress.read_text()) and len(curves)==240
    write(out/'curves.csv',curves)
    write(out/'snapshots.csv',snapshots)
    write(out/'scores.csv',scores)
    (out/'runtime.json').write_text(json.dumps(dict(cfg=cfg,wall=perf_counter()-start,
                torch=str(torch.__version__),states=len(scenes),labels=len(vi),checks=len(snapshots))))


if __name__=='__main__':
    verify(json.loads(Path('rpl.json').read_text()))
