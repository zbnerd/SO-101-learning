"""10.8-B empty-gripper observation routes only. Generated knots have no actuation API."""
import math
import numpy as np
import torch
from torch import nn
from phase10_zone_net import Encoder,SCALE

ROUTES=('quintic','rrt_connect','bc','act','diffusion','graph_diffusion','learned_rrt','residual')


def reference(delta):
    t=delta.new_tensor([.25,.5,.75])
    return (delta[:,None,:]*(10*t**3-15*t**4+6*t**5)[None,:,None]).flatten(1)


class Knots(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method=method
        if method=='act':
            self.queries=nn.Parameter(torch.randn(1,3,32)*.01)
            self.context=nn.Linear(35,64)
            self.decode=nn.TransformerDecoder(nn.TransformerDecoderLayer(
                32,4,64,0.,batch_first=True),1)
            self.out=nn.Linear(32,5)
        else:
            self.graph=method=='graph_diffusion'
            if self.graph:
                self.enc=Encoder('sage')
            width=35+17*('diffusion' in method)+32*self.graph
            self.predict=nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,15))

    def forward(self,x,delta,graph,truth=None):
        z=torch.cat([x,delta],1)
        if self.method=='act':
            y=self.decode(self.queries.expand(len(z),3,32),self.context(z).reshape(len(z),2,32))
            return self.out(y).flatten(1)
        if self.graph:
            z=torch.cat([z,self.enc(*graph)],1)
        if 'diffusion' in self.method:
            if truth is not None:
                t=torch.randint(1,25,(len(z),1),device=z.device)*math.pi/48
                eps=torch.randn_like(truth)
                noisy=t.cos()*truth+t.sin()*eps
                diff=self.predict(torch.cat((z,noisy,t.cos(),t.sin()),1))
                return diff, t.cos()*eps-t.sin()*truth
            gen=torch.Generator(device=z.device).manual_seed(803)
            y=torch.randn((len(z),15),device=z.device,generator=gen)
            for j in range(24,0,-1):
                t=torch.full_like(z[:,:1],j*math.pi/48)
                v=self.predict(torch.cat((z,y,t.cos(),t.sin()),1))
                y=math.cos(math.pi/48)*y-math.sin(math.pi/48)*v
            return y
        return self.predict(z)+(reference(delta) if self.method=='residual' else 0.)


def observation_windows(root,scenes,table,files):
    windows=[]
    kept=[]
    for j in (table['y'][:,1]==1).nonzero().flatten().tolist():
        i=int(table['parent'][j])
        if not (table['train'][i] or table['valid'][i]):
            continue
        key=(scenes[i]['seed'],table['names'][j])
        data=files[key]
        if data['issued']!='1':
            raise ValueError('unexecuted')
        path=root/('turn-%s-%s.npz'%key)
        from phase10_zone_fit import digest
        assert digest(path)==data['sha']
        with np.load(path) as replay:
            q=replay['q']
            assert len(q)==int(data['steps']) and q.shape[1]==6
            ticks=np.ceil(len(q)*np.array([.25,.5,.75])).astype(int)-1
            measured=q[ticks,:5]-table['sensor'][i,:5].numpy()
        windows.append((measured/np.array(SCALE)).flatten())
        kept.append(j)
    return torch.tensor(kept),torch.tensor(np.stack(windows),dtype=torch.float32)


def train_routes(root,scenes,d,files,epochs,outputs,curves):
    ids,y=observation_windows(root,scenes,d,files)
    starts=d['parent'][ids]
    train=d['train'][starts].nonzero().flatten()
    valid=d['valid'][starts].nonzero().flatten()
    delta=d['action'][ids,:5]/torch.tensor(SCALE)
    if len(valid)==0 or len(train)==0:
        raise ValueError('need measured successful training and validation trajectories')
    def batch(idx):
        i=starts[idx]
        return d['sensor'][i],delta[idx],(d['base'][i],d['blank'][i],d['xyz'][i])
    for kind in ('bc','act','diffusion','graph_diffusion','residual'):
        torch.manual_seed(803)
        net=Knots(kind)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        for epoch in range(epochs):
            net.train()
            total=0.
            for j in train[torch.randperm(len(train))].split(64):
                if 'diffusion' in kind:
                    pred,label=net(*batch(j),truth=y[j])
                else:
                    pred,label=net(*batch(j)),y[j]
                loss=(pred-label).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                total+=float(loss.detach())*len(j)
            net.eval()
            with torch.no_grad():
                vl=(net(*batch(valid))-y[valid]).square().mean().item()
            curves.append(dict(kind='route_'+kind,epoch=epoch+1,count=len(train),
                               loss=total/len(train),validation=vl))
        outputs['route_'+kind]=net.state_dict()
    return len(train),len(valid)


def splice(motion,robot,mid,delta,planner,edge,use_rrt):
    """Sample intermediate segments; mandatory full 600 Hz checker runs after splicing."""
    cmd=robot.ctrl.copy()
    knots=[cmd+np.r_[x,0.] for x in (*mid,delta)]
    if not np.isfinite(knots).all() or not np.all((planner.lo<=knots)&(knots<=planner.hi)):
        return None
    route=[]
    q=cmd
    for dest in knots:
        if use_rrt:
            segment=motion.carry.connect(q.copy(),dest.copy(),edge,np.random.default_rng(803),
                                         planner.lo,planner.hi,budget=16)
            if not segment:
                return None
            route.extend(segment)
        else:
            route.append(dest)
        q=dest
    return motion.carry.trajectory(robot,route)
