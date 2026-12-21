"""Four separate policies share a batch, never parameters, labels or inferred scene truth."""
import torch
from torch import nn
from phase10_full_commands import initialize
from phase10_full_cache import pinned

KEYS=("bc","goal_bc","act","diffusion")


class Policies(nn.Module):
    def __init__(self,cfg,count,stats):
        super().__init__()
        self.networks=nn.ModuleDict()
        mode=cfg["mode"]
        for kind in KEYS:
            base="bc" if kind=="goal_bc" else kind
            ck=None
            if mode!="scratch":
                ck=torch.load(pinned(f"real4367_{base}_resume.pt",cfg["checkpoints"][base]),
                              map_location="cpu",weights_only=True)
            # BC and goal BC start from the same initialization.
            torch.manual_seed(cfg["seed"])
            net=initialize(base,count,mode,ck)
            if kind=="bc":
                nn.init.zeros_(net.task.weight)
                net.task.requires_grad_(False)
            self.networks[kind]=net
        for name in ("diff_mean","diff_sd"):
            self.register_buffer(name,torch.as_tensor(stats[name]))

    def forward(self,rgb,x,tasks,views,y):
        valid=torch.ones(y.shape[:2],dtype=torch.bool,device=x.device)
        return torch.stack([net(x,rgb,tasks,views,y,valid,self.diff_mean,self.diff_sd)
                            for net in self.networks.values()],dim=1)

    @torch.no_grad()
    def actions(self,rgb,x,tasks,views,seed):
        if self.training:
            raise ValueError("Set eval mode before proposal generation")
        out={}
        for key,net in self.networks.items():
            state=net._condition(x,rgb,tasks,views)
            if key=="act":
                out[key]=state
            elif key=="diffusion":
                ctx=net.context(state)
                z=torch.randn(len(x),8,6,device=x.device,
                              generator=torch.Generator(device=x.device).manual_seed(seed))
                for i in range(32,0,-4):
                    a,prev=net.ab[i],net.ab[i-4]
                    t=torch.full((len(x),),i,device=x.device,dtype=torch.long)
                    noise=net._noise(ctx,z,t)
                    clean=(z-(1-a).sqrt()*noise)/a.sqrt()
                    z=prev.sqrt()*clean+(1-prev).sqrt()*noise
                out[key]=z*self.diff_sd+self.diff_mean
            else:
                out[key]=net.head(state)[:,None]
        return out
