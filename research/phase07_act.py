"""Small ACT variant for the aligned SO-101 sample. No ground-truth actions at inference."""
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

import phase05_visual_features as vf
import phase06_bc_models as bc
import phase07_chunks as chunks

OUT = Path("/kaggle/working/act_check")
CHUNKS = "f6bf1824fc33a524fdd17829b2ee4c15713fbdb0a478967481997ebcaf65b730"
# Number of 30 Hz targets, past states, camera indices, use CVAE.
CONFIGS = {
    "state": (8,0,(),True), "history": (8,8,(),True),
    "overhead": (8,8,(0,),True), "wrist": (8,8,(1,),True),
    "k1": (1,8,(0,1),True), "k8": (8,8,(0,1),True), "k16": (16,8,(0,1),True),
    "no_cvae": (8,8,(0,1),False),
}
D, Z, BETA = 64, 8, 0.01


def data(device):
    path, = bc.api.ROOT.rglob("chunks.json")
    assert vf.digest(path)==CHUNKS
    report = json.loads(path.read_text())
    assert report["baseline_sha256"]==bc.BASELINE and report["split_sha256"]==vf.SPLIT
    assert report["source_sha256"]==vf.digest(Path(chunks.__file__))
    x,y,train,ep,rgb,stats = bc.load_data(device)
    src = path.with_name("chunks.npz")
    assert vf.digest(src)==report["chunks_sha256"]
    with np.load(src,allow_pickle=False) as p:
        assert np.array_equal(p["train"],train.cpu().numpy()) and np.array_equal(p["ep"],ep.cpu().numpy())
        assert np.allclose(p["target"][:,0],y.cpu().numpy())
        frame,origin = p["frame"],p["origin"]
        target = torch.as_tensor(p["target"],device=device,dtype=torch.float32)
        valid = torch.as_tensor(p["valid"],device=device)
    images = (rgb-stats["rgb_mean"].to(device))/stats["rgb_sd"].to(device)
    assert target.shape==(len(x),16,6) and valid.shape==target.shape[:2]
    assert valid[:,0].all() and torch.all(target[~valid]==0)
    return dict(x=x,train=train,images=images,stats=stats,ep=ep.cpu().numpy(),
                frame=frame,origin=origin,target=target,valid=valid,report=report)


def encoder(layers):
    block = nn.TransformerEncoderLayer(D,4,128,dropout=0.1,activation="gelu",batch_first=True,norm_first=True)
    return nn.TransformerEncoder(block,layers,norm=nn.LayerNorm(D),enable_nested_tensor=False)


class ACT(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.k,h,self.views,self.cvae = CONFIGS[name]
        self.width = 6*(h+1)
        self.state = nn.Linear(self.width,D)
        self.queries = nn.Parameter(torch.randn(1,self.k,D)*0.02)
        if self.views:
            self.vision = vf.VisualProbe("cnn","both").encoder[:-2]
            self.pos = nn.Parameter(torch.randn(1,len(self.views),12,D)*0.02)
        if self.cvae:
            self.action = nn.Linear(6,D)
            self.time = nn.Parameter(torch.randn(1,self.k,D)*0.02)
            self.posterior = encoder(1)
            self.params = nn.Linear(D,2*Z)
            self.z_token = nn.Linear(Z,D)
        self.context = encoder(2)
        block = nn.TransformerDecoderLayer(D,4,128,dropout=0.1,activation="gelu",batch_first=True,norm_first=True)
        self.decoder = nn.TransformerDecoder(block,2,norm=nn.LayerNorm(D))
        self.out = nn.Linear(D,6)
        for p in self.parameters():
            if p.ndim==2:
                nn.init.xavier_uniform_(p)

    def forward(self,x,images=None,actions=None,valid=None):
        state = self.state(x[:,:self.width]).unsqueeze(1)
        memory = [state]
        kl = x.new_zeros(len(x))
        if self.cvae:
            z = x.new_zeros(len(x),Z)
            if actions is not None:
                assert self.training and valid is not None
                mask = valid[:,:self.k]
                future = actions[:,:self.k].masked_fill(~mask.unsqueeze(-1),0)
                tokens = torch.cat([state,self.action(future)+self.time],dim=1)
                pad = torch.cat([torch.zeros_like(mask[:,:1]),~mask],dim=1)
                summary = self.posterior(tokens,src_key_padding_mask=pad)[:,0]
                mu,lv = self.params(summary).chunk(2,dim=1)
                lv = lv.clamp(-12,8)
                z = mu+torch.exp(.5*lv)*torch.randn_like(mu)
                kl = .5*(mu.square()+lv.exp()-1-lv).mean(1)
            memory.append(self.z_token(z).unsqueeze(1))
        if self.views:
            pair = images[:,list(self.views)]
            maps = self.vision(pair.flatten(0,1))
            tokens = maps.flatten(2).transpose(1,2).reshape(len(x),len(self.views),12,D)
            memory.append((tokens+self.pos).flatten(1,2))
        encoded = self.context(torch.cat(memory,dim=1))
        query = self.queries.expand(len(x),-1,-1)
        return self.out(self.decoder(query,encoded)),kl


def objective(pred,kl,target,valid):
    k = pred.shape[1]
    mask = valid[:,:k]
    err = (pred-target[:,:k]).abs().masked_fill(~mask.unsqueeze(-1),0)
    # Each anchor has unit weight even at the end of a demonstration.
    l1 = err.sum((1,2))/(6*mask.sum(1))
    return l1+BETA*kl, l1


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(43)
    d = data(torch.device("cpu"))
    idx = torch.cat([d["train"].nonzero().flatten()[:2],
                     (d["train"] & ~d["valid"][:,6]).nonzero().flatten()[:2]])
    x,im,y,mask = (d[k][idx] for k in ("x","images","target","valid"))
    assert len(x)==4 and (~mask[:, :8]).any()
    records = {}
    for name in CONFIGS:
        model = ACT(name)
        model.train()
        torch.manual_seed(123)
        p,kl = model(x,im,y,mask)
        loss,_ = objective(p,kl,y,mask)
        perturbed = y.masked_fill(~mask.unsqueeze(-1),1000.0)
        torch.manual_seed(123)
        p2,kl2 = model(x,im,perturbed,mask)
        loss2,_ = objective(p2,kl2,perturbed,mask)
        torch.testing.assert_close(loss,loss2,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(p,p2)
        model.eval()
        result,_ = model(x,im)
        control,_ = model(x,im)
        torch.testing.assert_close(result,control)
        assert result.shape==(4,model.k,6) and torch.isfinite(result).all() and torch.isfinite(loss).all()
        records[name]=dict(parameters=sum(a.numel() for a in model.parameters()),shape=list(result.shape),
                           masked_max_difference=float((loss-loss2).abs().max()))
    summary = dict(source_sha256=vf.digest(Path(__file__)),chunks_sha256=CHUNKS,split_sha256=vf.SPLIT,
                   bc_sha256=vf.digest(Path(bc.__file__)),encoder_sha256=vf.digest(Path(vf.__file__)),
                   configs=CONFIGS,models=records,torch=str(torch.__version__),numpy=np.__version__,
                   valid_steps=mask.sum(1).tolist(),seconds=perf_counter()-start)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"act_check.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
