"""CPU shadow models. Only depth-derived tensors reach forward(), never simulator labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phase110_data import OUT, ROOT, save, write
from phase109_collect import digest

CONFIG = json.loads((OUT/'design.json').read_text())
ARCH = CONFIG['networks']
SEEDS = CONFIG['seeds']
TASKS = CONFIG['views']
BATCH = 96


class CNN(nn.Module):
    """Spatial convolutions followed by a position-preserving readout."""
    def __init__(self,task):
        super().__init__()
        channels = {'pan':1,'top':2,'dual':4}[task]
        layers = []
        for out in (12,20,32,48):
            layers += [nn.Conv2d(channels,out,3,2,1,bias=False),nn.BatchNorm2d(out),nn.SiLU()]
            channels = out
        self.layers = nn.Sequential(*layers,nn.Flatten())
        self.width = 48*(16 if task=='pan' else 9)

    def forward(self,x):
        return self.layers(x)


class PointNet(nn.Module):
    """Shared point-wise MLP with symmetric pools. View identity is a sensor channel."""
    def __init__(self,task):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,24),nn.SiLU(),
                                    nn.Linear(24,32),nn.SiLU())
        self.width = 64

    def forward(self,x):
        h = self.layers(x)
        return torch.cat([h.amax(1),h.mean(1)],-1)


class Perception(nn.Module):
    def __init__(self,task,arch):
        super().__init__()
        self.encoder = {'cnn':CNN,'pointnet':PointNet}[arch](task)
        self.head = nn.Sequential(nn.Linear(self.encoder.width,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,64),nn.SiLU(),nn.Linear(64,18 if task=='pan' else 1))

    def forward(self,x):
        return self.head(self.encoder(x))


def sensor_input(task,arch,values):
    """Normalize by fixed camera workspace extents. No dataset statistics."""
    pan = task=='pan'
    if arch=='cnn':
        if pan:
            return values[:,None].float()/.05
        views = 1 if task=='top' else 2
        return values[:,:,:views].flatten(0,1).flatten(1,2).float()/.05
    if pan:
        v = values.float()/torch.tensor([.4,.4,.05])
        return F.pad(v,(0,1))
    views = 1 if task=='top' else 2
    v = values[:,:,:views].flatten(0,1).float()/torch.tensor([.08,.08,.05])
    camera = torch.arange(views,dtype=v.dtype)[None,:,None,None].expand(*v.shape[:-1],1)
    return torch.cat((v,camera),-1).flatten(1,2)


def key(task,arch):
    return ('pan' if task=='pan' else 'floor')+('_img' if arch=='cnn' else '_pts')


def split(path,tag,task,arch):
    files = [tag]
    if tag=='train' and task=='pan':
        files.append('near')
    batches = []
    for name in files:
        with np.load(path/(name+'.npz')) as a:
            x = sensor_input(task,arch,torch.from_numpy(a[key(task,arch)]))
            if task=='pan':
                labels = np.c_[a['contact'],a['gap']/50,a['center']/.25]
            else:
                # Each serialized pair is empty then occupied, asserted by physical overlap.
                labels = np.tile([[0],[1]],(len(a['seed']),1))
            batches.append((x,torch.as_tensor(labels,dtype=torch.float32)))
    return tuple(torch.cat(v) for v in zip(*batches))


def loss(task,output,y):
    if task!='pan':
        return F.binary_cross_entropy_with_logits(output,y)
    return (F.binary_cross_entropy_with_logits(output[:,:8],y[:,:8])
            +F.smooth_l1_loss(output[:,8:16],y[:,8:16],beta=.1)
            +F.smooth_l1_loss(output[:,16:],y[:,16:],beta=.05))


def outputs(task,pred):
    if task=='pan':
        return dict(prob=pred[:,:8].sigmoid().numpy(),gap=pred[:,8:16].clamp_min(0).numpy()*50,
                    center=pred[:,16:].numpy()*.25)
    return dict(prob=pred.sigmoid().numpy().reshape(-1,2))


@torch.inference_mode()
def predict(model,x):
    return torch.cat([model(v) for v in x.split(BATCH)])


def load_model(filename):
    data = torch.load(filename,map_location='cpu',weights_only=True)
    model = Perception(data['task'],data['arch'])
    model.load_state_dict(data['model'],strict=True)
    return model.eval()


def train(path,task,arch,seed,trainset,valid):
    torch.manual_seed(seed)
    name = f'{task}_{arch}_{seed}'
    file = path/(name+'.pt')
    model = Perception(task,arch)
    n = sum(p.numel() for p in model.parameters())
    epochs = CONFIG['epoch_budget'][task]
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
    x,y = trainset
    vx,vy = valid
    best = float('inf')
    history = []
    start = perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        running = 0.
        for ids in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            v = loss(task,model(x[ids]),y[ids])
            if not torch.isfinite(v):
                raise RuntimeError(name+' nonfinite training')
            v.backward()
            optimizer.step()
            running += v.item()*len(ids)
        model.eval()
        pred = predict(model,vx)
        err = loss(task,pred,vy).item()
        risk = 8 if task=='pan' else 1
        brier = (pred[:,:risk].sigmoid()-vy[:,:risk]).square().mean().item()
        gap = ((pred[:,8:16].clamp_min(0)-vy[:,8:16]).abs().mean().item()*50 if task=='pan' else '')
        history.append(dict(task=task,arch=arch,seed=seed,epoch=epoch,lr=optimizer.param_groups[0]['lr'],
                            train=running/len(x),val=err,brier=brier,mae_mm=gap))
        if err<best:
            best = err
            checkpoint = epoch
            torch.save(dict(task=task,arch=arch,seed=seed,epoch=epoch,model=model.state_dict()),file)
        schedule.step()
        if epoch==1 or epoch%4==0:
            print(name,epoch,round(err,5),round(brier,6),round(perf_counter()-start,1),flush=True)
    elapsed = perf_counter()-start
    restored = load_model(file)
    pred = predict(restored,vx)
    assert abs(loss(task,pred,vy).item()-best)<1e-6
    np.savez(path/(name+'_val.npz'),**outputs(task,pred))
    with torch.inference_mode():
        for _ in range(10):
            restored(vx[:1])
        timings = []
        for i in range(min(256,len(vx))):
            a = perf_counter()
            restored(vx[i:i+1])
            timings.append((perf_counter()-a)*1000)
    write(path/(name+'.csv'),history)
    save(path/(name+'.json'),dict(task=task,arch=arch,seed=seed,epoch=checkpoint,params=n,
         checkpoint=file.name,sha256=digest(file),train_seconds=elapsed,train_n=len(x),val_n=len(vx),
         batch=BATCH,p50_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)),
         train=history[checkpoint-1]['train'],val=best,brier=history[checkpoint-1]['brier'],
         python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
         source=digest(Path(__file__)),design=digest(OUT/'design.json')))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('task',choices=TASKS)
    parser.add_argument('arch',choices=ARCH)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path,task,arch = args.folder,args.task,args.arch
    trainset = split(path,'train',task,arch)
    valid = split(path,'val',task,arch)
    for seed in SEEDS:
        train(path,task,arch,seed,trainset,valid)


if __name__=='__main__':
    main()
