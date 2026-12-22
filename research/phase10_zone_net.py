"""Sensor-only action scores and proposals. No control, physics or teacher interface."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from phase10_zone_graph import DIM, NAMES

METHODS=('geometry','mlp','gcn','sage','gat','transformer','pointnet')
PROPOSALS=('fixed','uniform','random','geometric','conditional','cvae','diffusion','graph_diffusion')
SCALE=(1.4,.24,.26,.15,.20)


class Encoder(nn.Module):
    def __init__(self,method,width=32):
        super().__init__()
        self.method=method
        self.embed=nn.Linear(DIM,width)
        if method=='mlp':
            self.flat=nn.Sequential(nn.Linear(DIM*len(NAMES),64),nn.SiLU(),nn.Linear(64,width))
        elif method=='transformer':
            self.block=nn.TransformerEncoderLayer(width,4,width*2,dropout=0.,batch_first=True)
        elif method=='gat':
            self.pairs=nn.Linear(11,1)
            self.query=nn.Linear(width,width)
        elif method=='pointnet':
            self.point=nn.Sequential(nn.Linear(3,width),nn.ReLU(),nn.Linear(width,width))
        self.mix=nn.Linear(2*width,width)
        self.post=nn.Sequential(nn.Linear(width,width),nn.SiLU())

    def forward(self,nodes,edges,xyz):
        if self.method=='mlp':
            return self.flat(nodes.flatten(1))
        valid=nodes[:,:,11]>0
        x=F.silu(self.embed(nodes))*valid.unsqueeze(-1)
        if self.method=='pointnet':
            return self.mix(torch.cat((self.point(xyz).amax(1),x[:,-1]),1))
        if self.method=='transformer':
            x=self.block(x,src_key_padding_mask=~valid)
        else:
            w=(edges[:,:,:,6]+torch.exp(-edges[:,:,:,3]/.16))*edges[:,:,:,-1]
            degree=w.sum(2,keepdim=True).clamp(min=1)
            if self.method=='gcn':
                a=w/(degree*degree.transpose(1,2)).sqrt()
            elif self.method=='sage':
                a=w/degree
            else:
                logits=(self.query(x)@x.transpose(1,2))/math.sqrt(x.shape[2])
                logits=logits+self.pairs(edges).squeeze(-1)
                a=logits.masked_fill(~valid[:,None,:],-1e5).softmax(-1)
            x=self.mix(torch.cat((x,a@x),2))
            x=F.silu(x)
        return self.post((x*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp(min=1))


class Score(nn.Module):
    """Clearance, observation success, simulation cost and sweep rejection logits."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind not in ('geometry','rgb','rgb_new'):
            self.enc=Encoder(kind)
        if kind=='rgb_new':
            self.image=nn.Sequential(nn.Conv2d(3,8,5,3),nn.SiLU(),nn.Conv2d(8,16,3,2),
                                     nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(16,64))
        d=64 if kind.startswith('rgb') else 0 if kind=='geometry' else 32
        self.head=nn.Sequential(nn.Linear(d+36,48),nn.SiLU(),nn.Linear(48,4))

    def forward(self,nodes,edges,points,features,action,rgb):
        parts=[features,action]
        if self.kind.startswith('rgb'):
            parts.append(self.image(rgb) if self.kind=='rgb_new' else rgb)
        elif self.kind!='geometry':
            parts.append(self.enc(nodes,edges,points))
        return self.head(torch.cat(parts,1))


def masked_loss(pred,y):
    # Geometry and observed outcomes do not share a denominator.
    hit=y[:,1]>=0
    loss=F.binary_cross_entropy_with_logits(pred[:,0],y[:,0])
    loss=loss+F.binary_cross_entropy_with_logits(pred[:,3],y[:,3])
    if hit.any():
        loss=loss+F.binary_cross_entropy_with_logits(pred[hit,1],y[hit,1])
    timed=y[:,2]>=0
    if timed.any():
        loss=loss+F.smooth_l1_loss(pred[timed,2],y[timed,2])
    return loss


class Proposal(nn.Module):
    """Conditional endpoint deltas. D5 cosine velocity objective with a new target space."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.graph=kind=='graph_diffusion'
        if self.graph:
            self.enc=Encoder('sage')
        dim=30+32*self.graph
        if kind=='cvae':
            self.latent=nn.Sequential(nn.Linear(dim+5,64),nn.SiLU(),nn.Linear(64,12))
        extra={'conditional':1,'cvae':6,'diffusion':7,'graph_diffusion':7}[kind]
        self.decoder=nn.Sequential(nn.Linear(dim+extra,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,5))

    def context(self,x,n,e,pts):
        return torch.cat((x,self.enc(n,e,pts)),1) if self.graph else x

    def forward(self,x,n,e,pts,y):
        z=self.context(x,n,e,pts)
        if self.kind=='conditional':
            return F.smooth_l1_loss(self.decoder(torch.cat((z,y[:,:1].sign()),1)),y)
        if self.kind=='cvae':
            mu,logvar=self.latent(torch.cat((z,y),1)).chunk(2,1)
            logvar=logvar.clamp(-8,8)
            code=mu+(.5*logvar).exp()*torch.randn_like(mu)
            error=(self.decoder(torch.cat((z,code),1))-y).square().mean()
            return error+.005*(mu.square()+logvar.exp()-1-logvar).mean()
        t=torch.randint(1,25,(len(y),1),device=y.device)*math.pi/48
        a,b=t.cos(),t.sin()
        noise=torch.randn_like(y)
        v=self.decoder(torch.cat((z,a*y+b*noise,a,b),1))
        return (v-(a*noise-b*y)).square().mean()

    @torch.no_grad()
    def draw(self,x,n,e,pts,k,generator):
        z=self.context(x,n,e,pts).repeat_interleave(k,0)
        def noise(w):
            return torch.randn((len(z),w),device=z.device,generator=generator)
        if self.kind in ('conditional','cvae'):
            cond=noise(6) if self.kind=='cvae' else ((torch.arange(len(z),device=z.device)%2)*2-1.)[:,None]
            y=self.decoder(torch.cat((z,cond),1))
        else:
            y=noise(5)
            for j in range(24,0,-1):
                t=torch.full_like(y[:,:1],math.pi*j/48)
                a,b=t.cos(),t.sin()
                v=self.decoder(torch.cat((z,y,a,b),1))
                y=math.cos(math.pi/48)*y-math.sin(math.pi/48)*v
        return (y*torch.tensor(SCALE,device=z.device)).reshape(len(x),k,5)
