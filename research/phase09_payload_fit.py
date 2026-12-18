"""9q-f, paired feature ablations. Predict a segment relative to the last issued command."""
import csv
from pathlib import Path
import json
import numpy as np

from phase09_goal_bc import LENGTH,predict
from phase09_range import rig,h,identity
import phase09_pinch as arm


def feature(p,x,key):
    if key=="A":
        return np.r_[x[:57],x[60:63]]
    if key=="B":
        return np.r_[x[:54],x[57:63]]
    _,axis = arm.pose(p,x[:6])
    rot = p.d.body("gripper").xmat.reshape(3,3)
    relative = rot.T@x[57:60]
    angle = np.arctan2(x[61],x[60])-2*axis
    local = np.r_[relative,np.cos(angle),np.sin(angle),x[62]]
    if key=="C":
        return np.r_[x[:54],local]
    if key in "DE":
        return np.r_[x[:6],local,x[-2:]]
    raise ValueError(key)


def nominal(p,x,ctrl):
    """Fixed 28 mm schedule. Choose the symmetric representative nearest the wrist."""
    _,axis = arm.pose(p,x[:6])
    yaw = .5*np.arctan2(x[61],x[60])
    yaw += np.pi*round((axis-yaw)/np.pi)
    target = arm.Target(x[54:56],yaw,.028,x[56]*2)
    if x[-1]:
        u = arm.closure(p,ctrl,target,"center")
    else:
        u = arm.path(p,ctrl,target,.018,arm.angle_for(p,.037),40)
    if u is None:
        return None
    return np.pad(u-ctrl,((0,50-len(u)),(0,0)),mode="edge").ravel()


def policy(p,x,ctrl,model):
    key = str(model["key"])
    u = predict(model,feature(p,x,key))
    if key=="E":
        base = nominal(p,x,ctrl)
        if base is None:
            return None
        u += base
    return u.reshape(50,6)[:50 if x[-1] else 48]+ctrl


def fit(x,y,alpha):
    mx,my = x.mean(0),y.mean(0)
    scale = np.maximum(1e-5,x.std(0))
    a = (x-mx)/scale
    # Min-norm OLS and regularized least squares share training-only scaling.
    w = np.linalg.lstsq(np.vstack((a,np.eye(a.shape[1])*np.sqrt(alpha))),
                        np.vstack((y-my,np.zeros((a.shape[1],y.shape[1])))),rcond=1e-10)[0]
    return dict(mx=mx,my=my,scale=scale,w=w)


def load():
    path, = Path("/kaggle/input").rglob("segments.csv")
    source, = Path("/kaggle/input").rglob("experts.csv")
    samples = []
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["split"]!="train" or r["mode"]!="fsm" or r["success"]!="1":
                continue
            seed = int(r["seed"])
            for stage in LENGTH:
                with np.load(path.with_name(f"{seed}_{stage}.npz")) as d:
                    samples.append(("prior",seed,stage,d["x"],d["observed"][13:19],d["y"]))
    assert len(samples)==34
    with source.open() as f:
        experts = list(csv.DictReader(f))
    assert len({x["scene"] for x in experts})==len(experts)==len({x["seed"] for x in experts})
    for r in sorted(experts,key=lambda x:x["seed"]):
        if int(r["accepted"]):
            seed = int(r["seed"])
            with np.load(source.with_name(f"expert_{seed}.npz")) as d:
                for stage in LENGTH:
                    v = d[stage]
                    samples.append((r["split"],seed,stage,v[:65],v[65:71],v[71:]))
    return samples


def study(p):
    samples = load()
    codes = "ABCDE"
    rows,metrics,selection = [],[],[]
    values = {}
    for split,seed,stage,x,c,y in samples:
        base = nominal(p,x,c)
        features = {k:feature(p,x,k) for k in codes}
        values[seed,stage] = (features,base)
        rows.append(dict(split=split,seed=seed,stage=stage,x=x[54],y=x[55],z=x[56],
            dx=x[57],dy=x[58],dz=x[59],width=x[62],base_ik=int(base is not None),
            residual_rms_deg=np.degrees(np.mean((base-y)**2)**.5) if base is not None else None,
            **{f"q{j}":v for j,v in enumerate(x[:6])}))
    h.write("features.csv",rows)
    counts = {k:sum(r[0]==k for r in samples)//2 for k in ("train","val","offline","prior")}
    assert counts["val"]>=1
    train = [i for i in samples if i[0]=="train"]
    prior = [i for i in samples if i[0]=="prior"]
    pools = {"prior17":prior,"wide_all":train,"mixed":prior+train}
    for n in (17,50,100):
        if len(train)>2*n:
            pools["wide"+str(n)] = train[:2*n]
    best = None
    frozen = []
    for pool,ts in pools.items():
        if len(ts)<4:
            continue
        for key in codes:
            xs,ys = [],[]
            for _,s,stage,x,c,y in ts:
                f,b = values[s,stage]
                if key=="E" and b is None:
                    continue
                xs.append(f[key])
                ys.append(y-b if key=="E" else y)
            if len(xs)<4:
                continue
            for alpha in (0.,.01,1.,10.):
                model = dict(fit(np.array(xs),np.array(ys),alpha),key=key)
                checks = score(p,samples,values,pool,key,alpha,model,"val")
                metrics.extend(checks)
                fails = sum(not r["valid"] for r in checks)
                loss = np.mean([r["rmse_deg"] for r in checks if r["valid"]]) if fails<len(checks) else 1e6
                rank = (fails,loss)
                selection.append(dict(pool=pool,key=key,alpha=alpha,train_rows=len(xs),failures=fails,
                                      mean_valid_deg=loss if fails<len(checks) else None))
                if best is None or rank<best:
                    best = rank
                    winner = selection[-1]
                    np.savez(h.OUT/"local_bc.npz",**model)
                frozen.append((pool,key,alpha,model))
    # No feedback from the independent prediction split to selection.
    for pool,key,alpha,m in frozen:
        metrics.extend(score(p,samples,values,pool,key,alpha,m,"offline"))
    h.write("errors.csv",metrics)
    h.write("selection.csv",selection)
    (h.OUT/"runtime.json").write_text(json.dumps(dict(samples=counts,chosen=winner,
        numpy=np.__version__,mujoco=p.mj.__version__),indent=2))


def score(p,samples,values,pool,key,alpha,m,split):
    out = []
    for subset,s,stage,x,c,y in samples:
        if subset!=split:
            continue
        f,b = values[s,stage]
        row = dict(split=split,seed=s,stage=stage,pool=pool,key=key,alpha=alpha,valid=0)
        out.append(row)
        if key=="E" and b is None:
            row.update(reason="template_ik")
            continue
        pred = predict(m,f[key])+(b if key=="E" else 0)
        delta = (pred-y).reshape(-1,6)[:LENGTH[stage]]
        u = pred.reshape(-1,6)[:LENGTH[stage]]+c
        feasible = np.all((u>=p.lo)&(u<=p.hi))
        rate = np.all(arm.rates(c,u)<=arm.MAX_RATE)
        row.update(valid=int(feasible and rate),in_range=int(feasible),rate_ok=int(rate),
            reason="range" if not feasible else "rate" if not rate else "clear",
            rmse_deg=np.degrees(np.mean(delta**2)**.5),
            **{f"mae{j}":v for j,v in enumerate(np.degrees(abs(delta).mean(0)))})
        xyz = arm.pose(p,u[-1])[0].copy()
        true = arm.pose(p,u[-1]-delta[-1])[0]
        row["tcp_mm"] = 1000*np.linalg.norm(xyz-true)
    return out


if __name__=="__main__":
    with rig() as args:
        study(args[2])
