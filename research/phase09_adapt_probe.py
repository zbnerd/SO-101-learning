"""One-step counterfactuals. Never feed the scoring labels or controls to a policy."""
import torch

from phase09_adapt import models


@torch.no_grad()
def ablate(net,k,mode,d):
    net.eval()
    ix = d["val"][::48]
    keep = d["left"][ix-1]==d["left"][ix]+1
    ix = ix[keep]
    stats = d["stats"]
    out = []
    for change in ("normal","black","no_history"):
        x, rgb = d["x"][ix].clone(),d["rgb"][ix].clone()
        if change=="black":
            rgb.zero_()
        if change=="no_history":
            x[:,6:] = -stats["mean"][6:]/stats["sd"][6:]
        features = dict(x=x,rgb=rgb,stats=stats,noise=d["noise"][ix])
        delta = torch.cat([models.predict(net,k,features,b,stats)
                           for b in torch.arange(len(ix)).split(48)])
        pred = d["q"][ix,5]+delta[:,5]
        if change=="normal":
            ref = pred
        previous = d["a"][ix-1,5]
        positive = (d["a"][ix,5]-previous)<=-.001
        closed = (pred-previous)<=-.001
        out.append(dict(kind=k,mode=mode,change=change,points=len(ix),closed=int(closed.sum()),
                        positive=int(positive.sum()),tp=int((closed&positive).sum()),
                        fp=int((closed&~positive).sum()),
                        jaw_shift_deg=torch.rad2deg((pred-ref).square().mean().sqrt()).item()))
    return out
