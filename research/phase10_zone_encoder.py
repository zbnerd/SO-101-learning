"""Isolated missing frozen Diffusion encoder arm. Never re-fit the proposal checkpoint."""
from pathlib import Path
import json
from time import perf_counter

import cv2
import numpy as np
import torch
from phase10_zone_fit import (ROOT, OUT, digest, read, write, checkpoint, RealPolicy, Score,
                              masked_loss, quality, input_for)


def run(cfg):
    torch.set_num_threads(2)
    tic=perf_counter()
    datafile,=[p for p in ROOT.rglob('training.pt') if digest(p)==cfg['training']]
    data=torch.load(datafile,map_location='cpu',weights_only=True)
    src,=[p for p in ROOT.rglob('scenes.csv') if digest(p)==cfg['scenes']]
    bank={int(r['seed']):r for r in read(src)}
    assert len(data['seeds'])==len(bank)==648
    ck,=[p for p in ROOT.rglob('real4367_diffusion_resume.pt') if digest(p)==cfg['encoder']]
    weights=torch.load(ck,map_location='cpu',weights_only=True)
    assert weights['step']==9793
    policy=RealPolicy('diffusion',1081)
    policy.load_state_dict(weights['model'],strict=True)
    encoder=policy.encoder.eval().requires_grad_(False)
    images=[]
    for seed in data['seeds'].tolist():
        path=src.parent/'zone'/str(seed)/'sensor.npz'
        assert digest(path)==bank[seed]['sensor']
        with np.load(path) as a:
            images.append(cv2.resize(a['rgb0'],(128,96),interpolation=cv2.INTER_AREA))
    image=(torch.tensor(np.stack(images)).permute(0,3,1,2).float()/255.-.5)/.25
    with torch.no_grad():
        data['diffusion']=torch.cat([encoder(x) for x in image.split(32)])
    assert data['diffusion'].shape==(648,64)
    train=data['train'][data['parent']].nonzero().flatten()
    val=data['valid'][data['parent']].nonzero().flatten()
    assert len(train)==4000 and len(val)==800
    torch.manual_seed(cfg['seed'])
    head=Score('rgb')
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    curves=[]
    name='frozen_diffusion'
    output=OUT/('checkpoint_'+name+'.pt')
    start=perf_counter()
    for epoch in range(cfg['epochs']):
        total=0.
        head.train()
        for j in train[torch.randperm(len(train))].split(128):
            loss=masked_loss(head(*input_for(data,j,'diffusion')),data['y'][j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(j)
        head.eval()
        with torch.inference_mode():
            valid=masked_loss(head(*input_for(data,val,'diffusion')),data['y'][val]).item()
        curves.append(dict(kind=name,epoch=epoch+1,count=len(train),loss=total/len(train),validation=valid))
        checkpoint(output,dict(epoch=epoch+1,state=head.state_dict(),optimizer=opt.state_dict(),
                       rng=torch.get_rng_state(),config=cfg,curve=curves))
    elapsed=perf_counter()-start
    start=perf_counter()
    with torch.inference_mode():
        pred=head(*input_for(data,val,'diffusion'))
        prob=pred.sigmoid().numpy()
        y=data['y'][val].numpy()
        hit=y[:,1]>=0
        timed=y[:,2]>=0
        cost=np.abs(pred[timed,2].expm1().numpy()-np.expm1(y[timed,2])).mean()
    ms=(perf_counter()-start)*1000
    results=[dict(model=name,label=k,fit_s=elapsed,infer_ms=ms,mae_ms=cost,**quality(a,b))
             for k,a,b in [('path',y[:,0],prob[:,0]),('sweep',y[:,3],prob[:,3]),
                           ('observed',y[hit,1],prob[hit,1])]]
    write(OUT/'curves.csv',curves)
    write(OUT/'quality.csv',results)
    (OUT/'runtime.json').write_text(json.dumps(dict(config=cfg,weights=digest(output),wall=perf_counter()-tic)))


if __name__=='__main__':
    run(json.loads(Path('rpl.json').read_text()))
