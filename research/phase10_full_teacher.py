"""One destination class. Proposals, track consistency and quarantine, never inferred absences."""
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from phase10_full_cache import sha

REASONS=("not_eligible","missing","low_score","ambiguous","disagree","track_break",
         "unconfirmed_task","unreviewed_wrist","pseudo","reviewed_presence","reviewed_absence")
PSEUDO=8


def load_teachers(cfg,device):
    from phase10_rpl_bin import model
    nets=[]
    for key in ("E","D"):
        path,=[p for p in Path("/kaggle/input").rglob("rpl_bin_"+key+"/final.pt")
               if sha(p)==cfg["teachers"][key]]
        ck=torch.load(path,map_location="cpu",weights_only=True)
        assert ck["config"]["stage"]==key and ck["epoch"]==6
        net=model()
        net.load_state_dict(ck["net"],strict=True)
        nets.append(net.to(device).eval())
    return nets


def top(pred):
    # YOLO11-seg, nc=1. Compute the highest-confidence mask in the 96x128 prototype grid.
    x,(_,_,proto)=pred
    assert x.size(1)==37 and proto.shape[1:]==(32,96,128)
    score=x[:,4].float()
    conf,idx=score.max(1)
    selected=x.transpose(1,2)[torch.arange(len(x),device=x.device),idx].float()
    center=selected[:,:2,None]
    widths=selected[:,2:4,None]
    dist=(x[:,:2].float()-center).abs()
    disjoint=(dist>(widths+x[:,2:4].float())*.5).any(1)
    other=(disjoint & (score>=.25)).any(1)
    logits=torch.bmm(selected[:,5:][:,None,:],proto.float().flatten(2)).view(-1,96,128)
    lo,hi=(center-widths*.5)/4,(center+widths*.5)/4
    xx=torch.arange(128,device=x.device)[None,None,:]
    yy=torch.arange(96,device=x.device)[None,:,None]
    mask=(logits>0)&(xx>=lo[:,0:1])&(xx<hi[:,0:1])&(yy>=lo[:,1:])&(yy<hi[:,1:])
    return conf,mask,other


@torch.inference_mode()
def propose(nets,rgb):
    x=F.interpolate(rgb.permute(0,3,1,2).float()/255,(384,512),mode="bilinear",align_corners=False)
    with torch.autocast("cuda",enabled=x.is_cuda):
        a=top(nets[0](x))
        b=top(nets[1](x))
    mask=a[1]
    iou=(mask&b[1]).sum((1,2))/(mask|b[1]).sum((1,2)).clamp_min(1)
    aux=torch.stack((a[0],b[0],iou,(a[2]|b[2]).float()),1)
    if not torch.isfinite(aux).all():
        raise FloatingPointError("Invalid teacher")
    return mask.cpu().numpy(),aux.cpu().numpy()


def verdict(mask,aux,frame,ep,task,view,mentions):
    """Link adjacent mask detections by IoU, with no interpolation across occlusion or task boundaries."""
    a,b,iou,other=aux.T
    visible=mask.any((1,2))
    eligible=(a>=.80)&(b>=.80)&(iou>=.80)&(other==0)&visible
    order=np.lexsort((frame,view))
    l,r=order[:-1],order[1:]
    same=(view[l]==view[r])&(ep[l]==ep[r])&(task[l]==task[r])&(frame[r]-frame[l]==1)
    l,r=l[same],r[same]
    overlap=(mask[l]&mask[r]).sum((1,2))/np.maximum(1,(mask[l]|mask[r]).sum((1,2)))
    ok=(overlap>=.80)&eligible[l]&eligible[r]
    prev=np.zeros(len(mask),bool)
    after=prev.copy()
    prev[r]=ok
    after[l]=ok
    # A confirmed track needs at least three successive unique observations.
    middle=prev&after
    track=middle.copy()
    track[l]|=middle[r]
    track[r]|=middle[l]
    reason=np.select([(a<.25)|~visible,(a<.80)|(b<.80),other>0,iou<.80,~track,
                      ~mentions,view!=0],[1,2,3,4,5,6,7],default=PSEUDO).astype(np.uint8)
    return reason,track


def packed(mask):
    return np.packbits(mask.reshape(len(mask),12288),axis=1)
