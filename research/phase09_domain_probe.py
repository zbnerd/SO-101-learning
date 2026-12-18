"""9r-b. Paired frozen inferences. No predicted action is executed."""
import json
import platform
from time import perf_counter

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from phase09_source_audit import policy, scale, read, h, KINDS
from phase09_fsm_task import bins, cam


def lag_rows(q, a, source, seed):
    # Difference both series within the same episode, never across a boundary.
    dq, da = np.diff(q,axis=0), np.diff(a,axis=0)
    for lag in range(-8,9):
        i = np.arange(8,len(da)-8)
        for stage,mask in (("all",np.ones(len(i),bool)),("close",da[i,5]<=-.001),
                           ("open",da[i,5]>=.001),("level",abs(da[i,5])<.001)):
            j = i[mask]
            if len(j):
                delta = dq[j+lag]-da[j]
                yield dict(source=source,seed=seed,stage=stage,lag=lag,n=len(j),
                           **dict(zip(policy.sim.NAMES,(delta**2).sum(0))))


def domains(t,q,a,rgb,subset):
    xyz = []
    for v in q:
        t.d.qpos[t.qa] = v
        t.mj.mj_forward(t.m,t.d)
        xyz.append(t.tcp())
    # Same nominal FK used on both sources. No measured real TCP or object pose.
    pixels = np.array([np.mean(r[:,::4,::4],axis=(1,2)) for r in rgb])
    out = {f"tcp_{axis}_mm":x*1000 for axis,x in zip("xyz",np.array(xyz).T)}
    for view,colors in zip(("top","wrist"),pixels.transpose(1,2,0)):
        out.update({view+"_"+c:z for c,z in zip("RGB",colors)})
    for key,v in (("q",q),("action",a),("tracking",a-q)):
        for axis,x in zip(policy.sim.NAMES,np.rad2deg(v).T):
            out[key+"_"+axis] = x
    return out


def histograms(d):
    rows, hist = [], []
    for k,x in d["sim"].items():
        ref = d["real_val"][k]
        edges = np.histogram_bin_edges(np.concatenate([a[k] for a in d.values()]),bins=40)
        for origin,data in d.items():
            y = data[k]
            n = np.histogram(y,bins=edges)[0]
            assert n.sum()==len(y)
            rows.append(dict(source=origin,field=k,n=len(y),mean=y.mean(),sd=y.std(),min=y.min(),
                             p05=np.percentile(y,5),p95=np.percentile(y,95),max=y.max(),
                             w1_real_val=wasserstein_distance(ref,y)))
            hist += [dict(source=origin,field=k,left=l,right=r,count=m)
                     for l,r,m in zip(edges[:-1],edges[1:],n)]
    h.write("distribution.csv",rows)
    h.write("bins.csv",hist)


def scenes(t, renderer, row, q, ix):
    # Independent diagnostic fixtures with identical joints, camera and bin.
    for key, offset, width in (("base",0,28),("minus",-45,28),("plus",45,28),
                                ("absent",0,0),("small",0,20),("large",0,35)):
        t.configure(int(row["seed"]),False)
        parts = bins.layout(int(row["seed"]),row["shape"])
        parts[0]["xy"][1] += offset*.001
        if width:
            parts[0]["scale"] = width/28
        t.place(parts if width else parts[1:])
        imgs = []
        for j in ix:
            t.d.qpos[t.qa] = q[j]
            t.mj.mj_forward(t.m,t.d)
            imgs.append(policy.observe(t.mj,renderer,t.opts,t.d))
        yield key, torch.from_numpy(np.stack(imgs))


def predict(k, net, stats, inp, idx, rgb, eps, erase):
    raw = torch.as_tensor(scale.episode(inp),dtype=torch.float32)[idx]
    if erase:
        raw[:,6:] = 0
    x = (raw-stats["mean"])/stats["sd"]
    d = dict(x=x,rgb=rgb,noise=eps,stats=stats)
    z = torch.cat([policy.models.predict(net,k,d,part,stats)
                   for part in torch.arange(len(idx)).split(64)])
    assert torch.isfinite(z).all()
    return inp[idx]+z.numpy()


def confusion(a,p,ix,eps=.001):
    # Event reference is last expert setpoint. Only used AFTER inference.
    v = ix>0
    prev = a[ix[v]-1,5]
    def label(delta):
        return np.where(delta<=-eps,0,np.where(delta>=eps,2,1))
    y, z = label(a[ix[v],5]-prev), label(p[v,5]-prev)
    cm = np.bincount(3*y+z,minlength=9).reshape(3,3)
    onset = {}
    for name,signal in (("expert",y),("policy",z)):
        j = np.flatnonzero(signal==0)
        onset[name+"_first"] = int(ix[v][j[0]]) if len(j) else None
    return {**onset, **{f"n{i}{j}":int(cm[i,j]) for i in range(3) for j in range(3)}}


def probe(seed,src,models,cal,q,a,rgb,noise,contrasts,alternate,native=None):
    total = np.arange(len(q))
    idx = total[::4]
    if native is None:
        native = np.stack([policy.replay.from_angles(cal,r) for r in q])
    np.testing.assert_allclose(policy.replay.to_angles(cal,native),q,atol=1e-6,rtol=0)
    changes = np.diff(a[:,5],prepend=a[0,5])
    p0 = np.flatnonzero(changes<=-.001)
    p1 = np.flatnonzero(changes>=.001)
    phase = np.full(len(q),"hold",object)
    phase[changes<=-.001] = "close"
    phase[changes>=.001] = "open"
    if src=="sim" and len(p0) and len(p1):
        phase[:p0[0]] = "approach"
        phase[max(0,p0[0]-15):p0[0]] = "pre"
        phase[p1[-1]+1:] = "after"
    results,stages = [],[]
    for key,(net,stats,_) in models.items():
        origin,k = key.split("_")
        inp = native if origin=="real" else q
        def run(mode,ix,images,ref=None,scored=True):
            tic = perf_counter()
            pred = predict(k,net,stats,inp,ix,images,noise[ix],mode=="no_history")
            if origin=="real":
                pred = policy.replay.to_angles(cal,pred)
            e = np.rad2deg(pred-a[ix])
            diff = np.rad2deg(pred-(pred if ref is None else ref))
            out = dict(source=src,seed=seed,model=key,mode=mode,n=len(ix),wall=perf_counter()-tic,
                       joint_shift_sse=(diff**2).sum(),jaw_shift_sse=(diff[:,5]**2).sum(),
                       jaw_shift_deg=diff[:,5].sum(),closer=int((pred[:,5]<q[ix,5]-.001).sum()),
                       signed_gap_deg=np.rad2deg(pred[:,5]-q[ix,5]).sum(),start=int(ix[0]))
            jj = np.flatnonzero(pred[:,5]<q[ix,5]-.001)
            out["closer_first"] = int(ix[jj[0]]) if len(jj) else None
            if scored:
                out.update(sse=(e**2).sum(),absolute=abs(e).sum(),jaw_sse=(e[:,5]**2).sum(),
                           jaw_absolute=abs(e[:,5]).sum(),**confusion(a,pred,ix))
                if mode=="normal":
                    for name in np.unique(phase):
                        jj = phase==name
                        stages.append(dict(seed=seed,source=src,model=key,stage=name,n=jj.sum(),
                             closer=(pred[jj,5]<q[jj,5]-.001).sum(),jaw_sse=(e[jj,5]**2).sum()))
            results.append(out)
            return pred
        base = run("normal",total,rgb)
        if alternate is None:
            continue
        for mode in ("black","fixed","swap","no_top","no_wrist","no_history"):
            im = rgb[idx].clone()
            if mode=="black":
                im.zero_()
            if mode=="fixed":
                im[:] = rgb[0]
            if mode=="swap":
                im[:] = alternate[np.minimum(idx,len(alternate)-1)]
            if mode in ("no_top","no_wrist"):
                im[:,int(mode=="no_wrist")] = 0
            run(mode,idx,im,base[idx],False)
        if contrasts:
            j,variants = contrasts
            control = run("base",j,variants["base"],None,False)
            for mode,im in variants.items():
                if mode!="base":
                    run(mode,j,im,control,False)
    return results,stages


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    path, = policy.INPUT.rglob("policy.json")
    assert policy.digest(path)==policy.POLICY
    models = {"real_"+k:policy.load(k,json.loads(path.read_text())) for k in KINDS}
    for k in KINDS:
        _, net, split = read(k+"_100")
        models["sim_"+k] = net[k]
    t = cam.ParkedRig()
    import lerobot_calibration as cal
    t.configure(2,False)
    t.place([])
    cameras = {k:dict(fov=t.m.camera(k).fovy.tolist(),
                      pos=t.d.cam_xpos[t.m.camera(k).id].tolist(),
                      rotation=t.d.cam_xmat[t.m.camera(k).id].tolist()) for k in policy.sim.CAMERAS}
    meta = dict(models={k:w[2]["sha256"] for k,w in models.items()},python=platform.python_version(),
                torch=str(torch.__version__),mujoco=t.mj.__version__,numpy=np.__version__,
                cameras_at_home=cameras,cal=policy.sim.CAL,noise=policy.models.NOISE,
                split=split["split_sha256"],real=policy.models.DATA["video"],eps=.001)
    (h.OUT/"domain.json").write_text(json.dumps(meta,indent=2)+"\n")
    real = policy.models.read("video","cpu")
    q0 = policy.replay.to_angles(cal,real["q"].numpy())
    a0 = policy.replay.to_angles(cal,real["a"].numpy())
    ids,train = real["ep"],real["tr"]
    d,lags,results,phases = {},[],[],[]
    for name,mask in (("real_train",train),("real_val",~train)):
        d[name] = domains(t,q0[mask],a0[mask],real["rgb"][mask].numpy(),name)
        for seed in np.unique(ids[mask]):
            lags.extend(lag_rows(q0[ids==seed],a0[ids==seed],name,seed))
    val = sorted(scale.files("validation"),key=lambda r:int(r["seed"]))
    assert [int(r["seed"]) for r in val]==split["validation"]
    for row in val:
        assert policy.digest(row["path"])==row["sha256"]==split["files"][row["file"]]
    sim = []
    for row in val:
        with np.load(row["path"],allow_pickle=False) as f:
            assert np.array_equal(f["action"],f["subcommands"][:,-1])
            sim.append((f["q"],f["action"],torch.from_numpy(f["rgb"])))
        lags.extend(lag_rows(*sim[-1][:2],"sim",row["seed"]))
    d["sim"] = domains(t,*[np.concatenate([z[j] for z in sim]) for j in range(3)],"sim")
    histograms(d)
    h.write("lags.csv",lags)
    realset = [np.flatnonzero(ids==i) for i in np.unique(ids[~train])]
    for j,idx in enumerate(realset):
        res,st = probe(int(ids[idx[0]]),"real_val",models,cal,q0[idx],a0[idx],real["rgb"][idx],
                       real["noise"][idx],None,real["rgb"][realset[j-1]],real["q"][idx].numpy())
        results.extend(res)
        phases.extend(st)
        print("real",j,flush=True)
    offset = 0
    noise = torch.randn(11053,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    with t.mj.Renderer(t.m,height=96,width=128) as renderer:
        for j,(q,a,im) in enumerate(sim):
            contrasts,alternate = None,None
            if j<4:
                # Probe a separate stationary cube at fixed expert poses, including the close window.
                center = int(np.flatnonzero(a[:,5]<.38)[0])
                ix = np.arange(max(0,center-85),min(center+36,len(a)))
                contrasts = ix, dict(scenes(t,renderer,val[j],q,ix))
                alternate = sim[(j+1)%4][2]
            res,st = probe(int(val[j]["seed"]),"sim",models,cal,q,a,im,
                           noise[offset:offset+len(q)],contrasts,alternate)
            results.extend(res)
            phases.extend(st)
            offset+=len(q)
            h.write("responses.csv",results)
            h.write("periods.csv",phases)
            print("sim",j,offset,flush=True)
    assert offset==11053


if __name__=="__main__":
    main()
