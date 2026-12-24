"""Optional two-T4 replication. User launches manually, never dispatches motion."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from hashlib import sha256

import torch
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm
from phase10_zone_fit import (OUT,ROOT,digest,positive,supervised,checkpoint)
from phase10_zone_net import Proposal

CONFIGS=('conditional','cvae','diffusion','graph_diffusion')


def monitor(work,cfg):
    log=OUT/'dual.log'
    progress=OUT/'dual.json'
    total=len(CONFIGS)*len(cfg['seeds'])*cfg['epochs']
    with log.open('ab') as f,tqdm(total=total,unit='epoch',desc='관측 동작 제안',dynamic_ncols=True) as bar:
        proc=subprocess.Popen([sys.executable,'-u','-m','torch.distributed.run','--standalone',
            '--nproc_per_node=2','phase10_zone_dual.py'],cwd=work,stdout=f,stderr=subprocess.STDOUT)
        while True:
            done=proc.poll() is not None
            if progress.exists():
                info=json.loads(progress.read_bytes())
                bar.update(max(0,info['done']-bar.n))
                device=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits'],text=True).strip().replace('\n',' / ')
                bar.set_postfix_str(f"{info['config']}  loss {info['loss']:.4f}  GPU,%,MiB {device}")
            if done:
                break
            time.sleep(1)
    if proc.returncode:
        raise RuntimeError(log.read_text(errors='replace')[-3000:])


def train(cfg):
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group('nccl')
    assert torch.distributed.get_world_size()==2
    try:
        datafile,=[p for p in ROOT.rglob('training.pt') if digest(p)==cfg['training']]
        data=torch.load(datafile,map_location='cpu',weights_only=True)
        ids=positive(data).nonzero().flatten()
        val=((data['y'][:,1]==1)&data['valid'][data['parent']]).nonzero().flatten()
        assert len(ids)>1 and len(val)>0
        tr=tuple(a.cuda() for a in supervised(data,ids))
        va=tuple(a.cuda() for a in supervised(data,val))
        signature=sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        jobs=[(k,s) for k in CONFIGS for s in cfg['seeds']]
        for i,(kind,seed) in enumerate(jobs):
            torch.manual_seed(seed+rank)
            model=DistributedDataParallel(Proposal(kind).cuda(),device_ids=[rank])
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            filename=f'zone_{kind}_{seed}'
            files=[p for folder in (OUT,ROOT) for p in folder.rglob(filename+'-*.pt')]
            cursor=0
            history=[]
            for p in sorted(files,key=lambda f:f.name,reverse=True):
                try:
                    saved=torch.load(p,map_location='cpu',weights_only=True)
                except (RuntimeError,EOFError,OSError):
                    continue
                if saved['signature']!=signature or saved['epoch']<=cursor:
                    continue
                saved_best=saved
                model.module.load_state_dict(saved['model'])
                opt.load_state_dict(saved['optimizer'])
                cursor=saved['epoch']
                history=saved['history']
                torch.set_rng_state(saved['rng'][rank][0])
                torch.cuda.set_rng_state(saved['rng'][rank][1])
            torch.cuda.reset_peak_memory_stats()
            if rank==0 and cursor==cfg['epochs']:
                checkpoint(OUT/(filename+f'-{(cursor-1)%2}.pt'),saved_best)
                tmp=OUT/'dual.tmp'
                tmp.write_text(json.dumps(history[-1]))
                tmp.replace(OUT/'dual.json')
            for j in range(cursor,cfg['epochs']):
                order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed+j))
                # Equal batch counts on both ranks and no dropped sample.
                order=torch.cat((order,order[:len(order)%2]))[rank::2]
                model.train()
                stats=torch.zeros(4,device='cuda')
                for k in order.split(128):
                    loss=model(*(a[k] for a in tr))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    stats[0]+=loss.detach()*len(k)
                    stats[1]+=len(k)
                model.eval()
                with torch.no_grad():
                    stats[2]=model(*va)
                    stats[3]=torch.cuda.max_memory_allocated()/2**20
                torch.distributed.all_reduce(stats)
                states=[None,None]
                torch.distributed.all_gather_object(states,(torch.get_rng_state(),torch.cuda.get_rng_state()))
                if rank==0:
                    meta=dict(config=filename,done=i*cfg['epochs']+j+1,epoch=j+1,loss=float(stats[0]/stats[1]),
                              validation=float(stats[2]/2),average_peak_mib=float(stats[3]/2))
                    history.append(meta)
                    checkpoint(OUT/(filename+f'-{j%2}.pt'),dict(signature=signature,model=model.module.state_dict(),
                        optimizer=opt.state_dict(),epoch=j+1,rng=states,history=history))
                    temp=OUT/'dual.tmp'
                    temp.write_text(json.dumps(meta))
                    temp.replace(OUT/'dual.json')
                torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    train(json.loads(Path('rpl.json').read_text()))
