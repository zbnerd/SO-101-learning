"""D5 conditional transport proposals. No physics, admission or actuator access."""
import numpy as np

STEPS = (30,65,100)
SEEDS = (43,47,53,59)
WIDTH = 18 + 2*6*8*3
OUT = len(STEPS)*5
SCHEDULE = 24


def decision_frame(action):
    """First stationary hold after closure, found solely from the applied prefix."""
    for i in range(52, len(action)):
        past = action[i-52:i]
        if np.max(past[:,5]) < .34 and np.max(np.ptp(past,axis=0)) < .0001:
            return i
    raise ValueError("no sustained closed-arm dwell")


def encode(q, v, previous, image):
    # Two RGB views in top/wrist order. Area pooling 96x128 -> 6x8.
    assert image.shape == (2,96,128,3) and image.dtype == np.uint8
    rgb = image.reshape(2,6,16,8,16,3).mean(axis=(2,4))/255
    obs = np.r_[q, v, previous, rgb.ravel()].astype("f")
    assert obs.shape == (WIDTH,) and np.isfinite(obs).all()
    return obs


def target(action, i):
    labels = action[i+np.asarray(STEPS)-1,:5] - action[i-1,:5]
    if (not np.isfinite(labels).all() or np.ptp(action[i-1:i+max(STEPS),5]) > .001
            or np.max(abs(labels[:,0])) < .4):
        raise ValueError("not a held transfer window")
    return labels.ravel().astype("f")


def network():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(WIDTH+OUT+2,128),nn.SiLU(),nn.Linear(128,128),
                         nn.SiLU(),nn.Linear(128,OUT))


def angles(t):
    theta = (t.float()/SCHEDULE)*(np.pi/2)
    return theta.cos(), theta.sin()


def loss(net,x,y,generator):
    import torch
    t = torch.randint(1,SCHEDULE+1,(len(y),1),device=y.device,generator=generator)
    a,b = angles(t)
    eps = torch.randn(y.shape,device=y.device,generator=generator)
    v = net(torch.cat([x,a*y+b*eps,a,b],1))
    return (v - (a*eps-b*y)).square().mean()


def draw(net,x,generator,count=8):
    """Deterministic reverse chain for each distinct initial noise vector."""
    import torch
    x = x.repeat_interleave(count,dim=0)
    z = torch.randn((len(x),OUT),device=x.device,generator=generator)
    for k in range(SCHEDULE,0,-1):
        t = torch.full((len(z),1),k,device=z.device)
        a,b = angles(t)
        v = net(torch.cat([x,z,a,b],1))
        prev_a,prev_b = angles(t-1)
        z = prev_a*(a*z-b*v)+prev_b*(b*z+a*v)
    return z.reshape(-1,count,OUT)


def shadow(pl, samples, seed):
    """Read-only planner interface. No route accepted here may issue commands."""
    from unittest.mock import patch
    from phase09_payload_motion import forecast
    if samples.ndim!=2 or samples.shape[1]!=OUT:
        raise ValueError("expected K flattened trajectories")
    end, status, level = pl.waypoints("A",0,seed)
    if end is None:
        return [dict(status=status,planned=0)]
    rows = []
    for idx, delta in enumerate(samples):
        way = np.tile(pl.state.q,(len(STEPS),1))
        way[:,:5] += delta.reshape(-1,5)
        if not np.all((pl.p.lo<=way)&(way<=pl.p.hi)):
            rows.append(dict(proposal=idx,status="range",planned=0))
            continue
        with patch.object(pl,"waypoints",return_value=([*way,end[-1]],"proposal",level)):
            row,u,_ = pl.generate("diffusion",seed)
        row["proposal"] = idx
        if row["planned"]:
            row["landing"] = forecast(pl,u)
        rows.append(row)
    return rows
