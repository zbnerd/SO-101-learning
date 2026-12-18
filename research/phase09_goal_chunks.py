"""9p-a. Causal frozen action chunks and same-state perturbations, CPU only."""
from time import sleep
import numpy as np
import torch

from phase09_compare import KINDS, Task, rig, parallel
from phase09_scale_roll import FIRST, policy, read, rollout, identity

LIMIT = 90
N = 6


def chunk(kind, weights, history, images, noise, blank=False):
    """Every target in the chunk is relative to the SAME current observation."""
    net,s,_ = weights[kind]
    q = history[0]
    features = torch.from_numpy(np.r_[q,(q-history[1:]).ravel()])[None]
    x = (features-s["mean"])/s["sd"]
    rgb = torch.from_numpy(images)[None].permute(0,1,4,2,3).float()/255
    im = (rgb-s["rgb_mean"])/s["rgb_sd"]
    if blank:
        im = torch.zeros_like(im)
    if kind=="bc":
        delta = net(x,im)[:,None]
    elif kind=="act":
        delta = net(x,im)[0]
    else:
        delta = net.sample(x,im,noise,policy.models.STEPS)*s["diff_sd"]+s["diff_mean"]
    return (q+(delta[0]*s["action_sd"]).numpy()).astype(float)


class Actions:
    def __init__(self, kind, case, length):
        self.kind,self.case,self.length = kind,case,length
        self.sent = []
        self.q = []
        self.first = None

    @staticmethod
    def layout(layout):
        return layout

    def command(self,k,weights,history,rgb,noise):
        self.q.append(history[0].copy())
        if k==0:
            self.first=rgb.copy()
        if k%self.length==0:
            if self.case=="freeze":
                rgb=self.first
            if self.case=="no_history":
                history=history[:1].repeat(9,axis=0)
            self.plan=chunk(self.kind,weights,history,rgb,noise,self.case=="no_rgb")
            if not k and self.case=="base":
                u=policy.predict(self.kind,weights,history,rgb,noise,0.)
                np.testing.assert_array_equal(u,self.plan[0])
        u=self.plan[k%self.length]
        self.sent.append(u)
        return u, self.case!="hold"


def first(mask):
    found = np.flatnonzero(mask)
    return int(found[0]+1) if len(found) else None


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(index*.7)
    summaries,series=[],[]
    models={kind:read(kind+"_100")[1] for kind in KINDS}
    with rig() as args:
        t=args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in range(FIRST+index,FIRST+N,3):
                rec,tape=Task(*args,seed).perform(home=True)
                assert len(tape.frames)>LIMIT
                expert=np.array(tape.actions[:LIMIT*20]).reshape(LIMIT,20,6)
                ref=np.array([[f[k] for k in "xyz"] for f in tape.frames[1:LIMIT+1]])*1000
                full=np.asarray(tape.qpos)[:LIMIT+1,t.qa]
                e=expert[:,-1]
                prev=np.vstack([full[0],e[:-1]])
                linear=prev[:,None]+(e-prev)[:,None]*(np.arange(1,21)/20)[None,:,None]
                held=np.max(abs(expert-e[:,None]),axis=(1,2)) < 1e-9
                lerp=np.max(abs(expert-linear),axis=(1,2)) < 1e-9
                for kind,w in models.items():
                    cases=[("base",1),("hold",1),("no_rgb",1),("freeze",1),("no_history",1)]
                    if kind!="bc":
                        cases += [("chunk",4),("chunk",8)]
                    for case,length in cases:
                        p=Actions(kind,case,length)
                        (guard,raw),frames=rollout(t,camera,seed,kind+"_100",kind,w,True,LIMIT,probe=p)
                        n=len(frames)
                        pos=np.array([[f["tcp_"+k+"_mm"] for k in "xyz"] for f in frames]).reshape(-1,3)
                        err=np.linalg.norm(pos-ref[:n],axis=1)
                        q=np.asarray(p.q[:n])
                        pred=np.asarray(p.sent[:n])
                        change=np.diff(np.vstack([full[0],pred]),axis=0)
                        delta=np.diff(np.vstack([full[0],e[:n]]),axis=0)
                        reverse=(abs(change[:,4])>1e-5)&(abs(delta[:,4])>1e-5)&(change[:,4]*delta[:,4]<0)
                        key=dict(seed=seed,policy=kind,case=case,length=length)
                        summaries.append(dict(**key,frames=n,stop=raw["stop"],guard=guard["stop"],
                            guard_steps=guard["steps"],initial=raw["initial"],first_target=raw["first_target"],
                            outside=raw["clipped"],both=raw["bilateral"],min_mm=raw["closest_mm"],
                            first_1mm=first(err>=1),first_5mm=first(err>=5),first_reverse=first(reverse),
                            roll_reverse=int(reverse.sum()),expert_hold=int(held.sum()),
                            expert_linear_only=int((lerp&~held).sum()),
                            arm_rms_deg=np.degrees(np.mean((q[:,:5]-full[:n,:5])**2)**.5),
                            loop_ms=raw["loop_ms"],wall_s=raw["wall_s"]))
                        for i,f in enumerate(frames):
                            series.append(dict(**key,interval=i+1,tcp_error_mm=err[i],
                                distance_mm=f["after_distance_mm"],roll_cmd=pred[i,4],expert_roll=e[i,4],
                                reverse=int(reverse[i]),gap=f["after_gap_rad"]))
                        print(key,n,flush=True)
    return summaries,series


if __name__=="__main__":
    parallel(worker,("chunk_trials","chunk_trace"))
