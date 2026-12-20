"""9r-j. Counterfactual first targets on the identical robot and camera inputs."""
from pathlib import Path
import numpy as np
import torch
import phase09_pair_roll as base


def forecast(model,q,rgb,eps,steps=8,previous=None):
    net,s,_=model
    raw=np.concatenate([q[:,0],(q[:,:1]-q[:,1:]).reshape(len(q),48)],1)
    x=(torch.from_numpy(raw)-s["mean"])/s["sd"]
    im=(torch.from_numpy(rgb).permute(0,1,4,2,3).float()/255-s["rgb_mean"])/s["rgb_sd"]
    anchor=torch.from_numpy(q[:,:1])
    if eps is None:
        z=net(x,im)[0]
    else:
        if previous is None:
            z=net.sample(x,im,eps,steps)
        else:
            # Re-anchor shifted absolute targets, re-noise at t=16, use 8 reverse steps.
            from phase08_diffusion import reverse,forward_noise
            prior=torch.from_numpy(previous[:,[1,2,3,4,5,6,7,7]])
            norm=((prior-anchor)/s["action_sd"]-s["diff_mean"])/s["diff_sd"]
            z=forward_noise(norm,eps,net.ab[16])
            c=net.condition(x,im)
            for i in range(16,0,-2):
                t=torch.full((len(x),),i,dtype=torch.long)
                z=reverse(z,net.noise(c,z,t),net.ab[i],net.ab[i-2])
        z=z*s["diff_sd"]+s["diff_mean"]
    value=z*s["action_sd"]+anchor
    assert value.shape==(len(x),8,6) and torch.isfinite(value).all()
    return value.numpy()


def draw(seed):
    return torch.randn(900,8,6,generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    labels=["diffusion_real34_jaw","diffusion_real4367_jaw"]
    table=base.models_for(labels,0)
    samples,variations=[],[]
    for _,seed in base.PROTO["dev"]:
        def fixed(n):
            p,=Path("/kaggle/input").rglob(f"fixed_{n}.npz")
            return np.load(p,allow_pickle=False)
        with fixed(seed) as f,fixed(3700000+(seed+1-3700000)%6) as alt:
            q,rgb,ix,other=f["q"],f["rgb"],f["frame"],alt["rgb"]
        for label in labels:
            model=table[label]["diffusion"]
            vals=[]
            for k in [*range(803,833),"swap","rgb","zero","steps4","steps16"]:
                eps=draw(k if isinstance(k,int) else 803)
                if k=="swap":
                    eps[[155,158]]=eps[[158,155]]
                if k=="zero":
                    eps.zero_()
                out=forecast(model,q,other if k=="rgb" else rgb,eps[ix],
                             {"steps4":4,"steps16":16}.get(k,8))[:,0]
                vals.append(out)
                jaw=out[:,5].astype(float)
                delta=np.diff(jaw)
                samples.append(dict(seed=seed,policy=label,noise=k,peak=ix[jaw.argmax()],
                                    reopen=sum((delta>.001)&(np.minimum.accumulate(delta)<-.001)),
                                    lag1=np.corrcoef(delta[:-1],delta[1:])[0,1],
                                    rms_change=np.mean((jaw-vals[0][:,5])**2)**.5,
                                    **{f"j{t}":a for t,a in zip(ix,jaw)}))
            for ax in range(6):
                v=np.array(vals)[:30,:,ax].astype(float)
                variations.append(dict(seed=seed,policy=label,axis=ax,
                                       variance=np.var(v,axis=0,ddof=1).mean()))
            print("OK",seed,label,flush=True)
    base.h.write("noise.csv",samples)
    base.h.write("variation.csv",variations)


if __name__=="__main__":
    main()
