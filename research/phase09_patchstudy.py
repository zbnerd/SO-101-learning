"""Small CPU classifiers on identical camera proposals, never controller inputs."""
from copy import deepcopy
import json
import resource
from time import perf_counter
import cv2
import numpy as np
import torch
from torch import nn

import phase09_multiscore as score
from phase09_multiscore import cat, h, metrics
from phase09_scene_view import load

C=len(cat.NAMES)
SEED=2170000


def inputs(split):
    images,proposals,rows=score.data(split)
    crops,features,labels,ids=[],[],[],[]
    for image,regions,row in zip(images,proposals,rows,strict=True):
        gt=row["gt"]
        boxes=np.array([o["box"] for o in gt]).reshape(-1,4)
        for f in regions["depth"]:
            x,y,a,b=f["box"]
            overlap=metrics.iou(np.asarray(f["box"]),boxes)
            label=gt[overlap.argmax()]["cls"] if len(gt) and overlap.max()>=.5 else -1
            patch=np.dstack([image[y:b,x:a]*f["crop"][...,None],255*f["crop"].astype(np.uint8)])
            features.append(f["features"])
            crops.append(cv2.resize(patch,(24,24)))
            labels.append(label if label>=0 else C)
            ids.append(row["seed"])
    x=torch.from_numpy(np.stack(crops)).permute(0,3,1,2).float()/255
    return x,np.stack(features),torch.tensor(labels),np.array(ids)


class Vision(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="vit":
            self.embed=nn.Conv2d(4,32,6,6)
            self.pos=nn.Parameter(torch.randn(1,16,32)*.02)
            self.body=nn.TransformerEncoderLayer(32,4,64,dropout=.05,batch_first=True,activation="gelu")
        else:
            self.embed=nn.Sequential(nn.Conv2d(4,32,4,4),nn.BatchNorm2d(32),nn.ReLU())
            self.body=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),
                                    nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32))
        self.fc=nn.Linear(32,C+1)

    def forward(self,x):
        z=self.embed(x)
        if self.kind=="vit":
            pooled=self.body(z.flatten(2).transpose(1,2)+self.pos).mean(1)
        else:
            pooled=torch.relu(self.body(z)+(z if self.kind=="resnet" else 0)).mean((2,3))
        return self.fc(pooled)


def fit(kind,train,val,history):
    torch.manual_seed(SEED)
    net=Vision(kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    x,_,y,_=train
    best=None
    tick=perf_counter()
    for epoch in range(1,13):
        net.train()
        total=0.
        for idx in torch.randperm(len(y),generator=torch.Generator().manual_seed(SEED+epoch)).split(64):
            loss=nn.functional.cross_entropy(net(x[idx]),y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(idx)
        net.eval()
        with torch.no_grad():
            z=net(val[0])
            value=float(nn.functional.cross_entropy(z,val[2]))
        history.append(dict(kind=kind,epoch=epoch,train=total/len(y),validation=value,
                            accuracy=float((z.argmax(1)==val[2]).float().mean())))
        if best is None or value<best[0]:
            best=value,epoch,deepcopy(net.state_dict())
    net.load_state_dict(best[2])
    path=h.OUT/(kind+"_patch.pt")
    torch.save(dict(state=best[2],labels=cat.NAMES,seed=SEED),path)
    return net,dict(epoch=best[1],seconds=perf_counter()-tick,sha=h.digest(path),
                    parameters=sum(p.numel() for p in net.parameters()))


def infer(method,net,tree,x,f):
    if method=="depth":
        p=np.zeros((len(f),C+1))
        p[:,tree.classes_.astype(int)]=tree.predict_proba(f)
        return p
    return net(x).softmax(-1).numpy()


def main():
    torch.set_num_threads(2)
    tree,_,_=load()
    train,val=inputs("train"),inputs("validation")
    history,nets,settings=[],{"depth":None},{}
    for name in ("cnn","resnet","vit"):
        nets[name],settings[name]=fit(name,train,val,history)
    rows,classes=[],[]
    with torch.no_grad():
        for split in ("validation","test","variant","partial","unknown"):
            x,f,y,ids=inputs(split)
            gold=y.numpy()
            predictions={}
            timings={}
            for method,net in nets.items():
                predictions[method]=infer(method,net,tree,x,f)
                times=[]
                for idx in range(min(60,len(x))):
                    tick=perf_counter()
                    infer(method,net,tree,x[idx:idx+1],f[idx:idx+1])
                    times.append((perf_counter()-tick)*1000)
                timings[method]=np.percentile(times,95)
            predictions["hybrid"]=.75*predictions["depth"]+.25*predictions["vit"]
            for name,p in predictions.items():
                labels=np.where(p.max(1)>=.5,p.argmax(1),C)
                matched=gold<C
                acc=np.mean(labels[matched]==gold[matched]) if matched.any() else None
                rows.append(dict(split=split,model=name,instances=len(y),known=int(matched.sum()),
                    correct=int(np.sum((gold==labels)&matched)),known_accuracy=acc,
                    coverage=np.mean(labels<C),other=int((~matched).sum()),
                    false_known=int(np.sum((gold==C)&(labels<C))),single_ms_p95=timings.get(name)))
                for c,key in enumerate((*cat.NAMES,"unknown_or_background")):
                    if (gold==c).any():
                        classes.append(dict(split=split,model=name,name=key,n=int((gold==c).sum()),
                            correct=int(((gold==c)&(labels==c)).sum()),held=int(((gold==c)&(labels==C)).sum())))
    h.write("patch_history.csv",history)
    h.write("patch_accuracy.csv",rows)
    h.write("patch_classes.csv",classes)
    (h.OUT/"patch.json").write_text(json.dumps(dict(models=settings,seed=SEED,torch=torch.__version__,
        proposals=len(train[2]),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))


if __name__=="__main__":
    main()
