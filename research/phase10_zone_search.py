"""10.8. Bounded, reversible search on proposals only. No MuJoCo command API."""
from dataclasses import dataclass
from heapq import heappush,heappop
import math
import numpy as np
import torch
from scipy.stats import qmc
from phase10_zone_net import Proposal,Score
from phase10_zone_graph import edges
from phase10_zone_fit import camera,points


@dataclass
class Query:
    features: np.ndarray
    nodes: np.ndarray
    points: np.ndarray
    ctrl: np.ndarray
    preferred: float


def forward_input(query,count):
    return tuple(torch.as_tensor(a,dtype=torch.float32)[None].expand(count,*a.shape)
                 for a in (query.features,query.nodes,edges(query.nodes),query.points))


def propose(kind,query,count=32,seed=803,network=None):
    """No joint clipping. Joint and derivative violations must remain visible downstream."""
    q=query.ctrl
    preferred=query.preferred
    if kind=='fixed':
        d=np.zeros((4,5))
        d[:,0]=[-1.4-q[0],1.4-q[0],preferred/2-q[0],-q[0]]
        d[3,1]=-.18
        return d[:count]
    if kind in ('uniform','random','geometric'):
        f=qmc.Halton(5,scramble=False)
        f.fast_forward(1)
        data=np.random.default_rng(seed).uniform(size=(count,5)) if kind=='random' else f.random(count)
        d=qmc.scale(data,[-1.4,-.24,-.08,-.15,-.2],[1.4,.05,.26,.15,.2])
        if kind=='geometric':
            # Geometry-based view ordering across the same unlabelled low-discrepancy sequence.
            pts=query.points
            rim=pts[(pts[:,2]>.043)&(pts[:,2]<.055)]
            if len(rim):
                angles=np.arctan2(rim[:,1],rim[:,0])
                gain=np.mean(np.abs(np.angle(np.exp(1j*(angles[None]+d[:,:1]))))>=.47,1)
                d=d[np.argsort(-(gain-.08*np.linalg.norm(d,axis=1)),kind='stable')]
        return d
    if network is None:
        raise ValueError('missing generator')
    return network.draw(*forward_input(query,1),count,torch.Generator().manual_seed(seed))[0].numpy()


def quintic(robot,delta,motion):
    if np.shape(delta)!=(5,) or not np.isfinite(delta).all() or max(abs(delta))>np.pi:
        raise ValueError('invalid proposal')
    n=len(motion.yaw_path(robot,robot.ctrl[0]+max(abs(delta))))-7
    return robot.ctrl+np.r_[motion.arm.ramp(n),np.ones(7)][:,None]*np.r_[delta,0.]


def paths(query,robot,motion,kind,deltas):
    for j,d in enumerate(deltas):
        if kind=='fixed':
            u=motion.yaw_path(robot,robot.ctrl[0]+d[0])
            if j==3:
                u[:-7,1]+=motion.arm.ramp(len(u)-7)*d[1]
                u[-7:,1]+=d[1]
            yield u
        else:
            try:
                yield quintic(robot,d,motion)
            except ValueError:
                yield None


def load_models(file,expected):
    from phase10_zone_fit import digest
    if digest(file)!=expected:
        raise ValueError('weight mismatch')
    weights=torch.load(file,map_location='cpu',weights_only=True)['weights']
    models={}
    for key in ('sage','gat','geometry','station','conditional','cvae','diffusion','graph_diffusion'):
        net=(Score(key) if key in ('sage','gat','geometry') else camera() if key=='station' else Proposal(key))
        net.load_state_dict(weights[key],strict=True)
        models[key]=net.eval().requires_grad_(False)
    return models


@torch.no_grad()
def evaluate(model,query,options,vertices):
    n=len(options)
    nodes=np.repeat(query.nodes[None],n,0)
    nodes[:,-1,:14]=vertices
    actions=np.stack([np.r_[u[-1,:5]-query.ctrl[:5],len(u)/30] for u in options])
    features,_,_,pts=forward_input(query,n)
    pred=model(torch.tensor(nodes).float(),torch.tensor(np.stack(list(map(edges,nodes)))).float(),
               pts,features,torch.tensor(actions).float(),features)
    out=pred.sigmoid()
    out[:,2]=pred[:,2].clamp(0,12).expm1()
    return out.numpy()


def budgeted(candidates,learned,budget,previous=()):
    """Lazy best-first expansion. Only a verifier may convert a proposal into a plan."""
    fringe=[]
    seen=set(previous)
    for index,c in enumerate(candidates):
        key=tuple(np.rint(np.asarray(c['delta'])*1000))
        if key in seen or not np.isfinite(key).all():
            continue
        seen.add(key)
        cost=c['seconds']+.10*sum(abs(np.asarray(c['delta'])))
        if learned:
            pg,ps,ms,sweep=c['prediction']
            if not np.isfinite([pg,ps,ms,sweep]).all():
                continue
            cost=cost+ms/1000-math.log(max(1e-8,pg*ps))+.25*sweep
        heappush(fringe,(cost,index))
    for rank in range(min(budget,len(fringe))):
        score,index=heappop(fringe)
        yield rank,index,score


def contingent(actions,probability,cost,verify,limit=4):
    """Visit observation→verification branches without rewarding repeated scans."""
    if limit<1:
        return
    parent=-1
    avoid=set()
    for step in range(limit):
        heap=[]
        for a in actions:
            if a in avoid:
                continue
            p=probability[a]
            if not np.isfinite([p,cost[a]]).all() or not 0<=p<=1 or cost[a]<0:
                continue
            heappush(heap,(cost[a]-math.log(max(1e-8,p)),a))
        if not heap:
            return
        priority,choice=heappop(heap)
        avoid.add(choice)
        outcome=verify(choice)
        yield dict(node=step,parent=parent,action=choice,cost=priority,reason=outcome)
        parent=step
        if outcome not in ('occluded','uncertain','unobserved','target_scene','next'):
            return
