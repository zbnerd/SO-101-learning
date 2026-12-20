"""9r-g CPU. Fixed expert histories and identical noise across frozen policies."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from phase09_adapt import h, KINDS, models, policy, read, scale, source, zero_stats
from phase09_adapt_dose import GPU_CARD

OUT = Path("/kaggle/working")


def full(k, cal):
    manifest = json.loads(Path("training.json").read_text())["models"][k]
    path, = policy.INPUT.rglob("real4367_"+k+"_bin.pt")
    resume = path.with_name(path.name.replace("_bin.", "_resume."))
    record = dict(sha256=policy.digest(path), resume=policy.digest(resume))
    if k!="diffusion":
        assert record["sha256"]==manifest["export"]["export_sha256"]
        assert record["resume"]==manifest["export"]["resume_sha256"]
    item = torch.load(path, map_location="cpu", weights_only=True)
    assert item["kind"]==k and item["epoch"]==1 and item["fps"]==30
    assert item["revision"]=="4ab389c6f485606b44f48c01a6ab7db1906d1feb"
    assert item["task"].lower().strip().rstrip(".")=="place each object in the plastic bin"
    net = models.make("video",k)
    net.load_state_dict(item["state_dict"],strict=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    stats = zero_stats(item["stats"],cal)
    assert all(torch.isfinite(v).all() for v in stats.values())
    assert all((stats[a]>0).all() for a in ("sd","rgb_sd","action_sd","diff_sd"))
    return net.eval(),stats,record


def legacy(k,cal):
    net, stats, record = source(k)
    yield "real34", (net,zero_stats(stats,cal),record)
    yield "sim100", read(k+"_100")[1][k]
    card, = policy.INPUT.rglob("adapt_gpu.json")
    assert policy.digest(card)==GPU_CARD
    name = k+("_vision" if k=="bc" else "_full")+"_17_43"
    row, = [r for r in json.loads(card.read_text())["runs"] if r["name"]==name]
    path = card.with_name(name+".pt")
    assert policy.digest(path)==row["sha256"]
    item = torch.load(path,map_location="cpu",weights_only=True)
    assert item["units"]=="rad" and item["kind"]==k and item["split"]==row["split"]
    net = models.make("video",k)
    net.load_state_dict(item["state_dict"],strict=True)
    yield "transfer17", (net.eval(),item["stats"],row)


def infer(k,model,q,rgb,noise,mask="normal"):
    net, stats, _ = model
    x = torch.as_tensor(scale.episode(q),dtype=torch.float32)
    if mask=="history":
        x[:,6:] = 0
    data = dict(x=(x-stats["mean"])/stats["sd"],rgb=rgb,stats=stats)
    chunks = []
    start = perf_counter()
    for i in torch.arange(len(q)).split(48):
        u,im = models.inputs(data,i,stats)
        if mask=="rgb":
            im.zero_()
        if k=="bc":
            y = net(u,im)[:,None,:]
        elif k=="act":
            y = net(u,im)[0]
        else:
            y = net.sample(u,im,noise[i],models.STEPS)*stats["diff_sd"]+stats["diff_mean"]
        chunks.append(y*stats["action_sd"])
    outputs = torch.cat(chunks)
    seconds = perf_counter()-start
    assert torch.isfinite(outputs).all()
    return outputs.numpy()+q[:,None],seconds


def score(seed,name,q,a,z,seconds):
    pred = z[:,0]
    err = np.rad2deg(pred-a).astype(float)
    row = dict(seed=seed,policy=name,frames=len(a),seconds=seconds)
    for i in range(6):
        row[f"sse{i}"] = float(np.sum(err[:,i]**2))
        row[f"sae{i}"] = float(np.sum(abs(err[:,i])))
    future = np.arange(len(q))[:,None]+np.arange(z.shape[1])
    valid = future<len(q)
    seq = np.rad2deg(z[valid]-a[future[valid]]).astype(float)
    row.update(sequence_sse=float(np.sum(seq**2)),sequence_n=seq.size)
    truth = np.diff(a,axis=0)
    delta = pred[1:]-a[:-1]
    for label,axis,sign in (("close",5,-1),("open",5,1),("roll_pos",4,1),("roll_neg",4,-1)):
        t,g = truth[:,axis]*sign>=.001, delta[:,axis]*sign>=.001
        for key,m in zip(("tp","fp","fn","tn"),(t&g,~t&g,t&~g,~t&~g)):
            row[label+"_"+key]=int(m.sum())
    row["roll_reversed"]=int(((abs(truth[:,4])>=.001)&(abs(delta[:,4])>=.001)&
                              (truth[:,4]*delta[:,4]<0)).sum())
    for i,key in enumerate(("velocity","acceleration","jerk"),1):
        d = np.diff(err,n=i,axis=0)*30**i
        row[key+"_sse"] = float(np.sum(d*d))
        row[key+"_n"] = d.size
    return row


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    mj,cal,*_ = policy.replay.scene(False)
    val = sorted(scale.files("validation"),key=lambda r:int(r["seed"]))
    split = read("bc_100")[2]
    assert [int(r["seed"]) for r in val]==split["validation"] and len(val)==13
    noise = torch.randn(11053,8,6,generator=torch.Generator().manual_seed(models.NOISE))
    rows,weights=[],{}
    for k in KINDS:
        for label,model in [("real4367",full(k,cal)),*legacy(k,cal)]:
            name=k+"_"+label
            weights[name]={key:model[2][key] for key in ("sha256","resume") if key in model[2]}
            print(name,weights[name],flush=True)
            offset=0
            for r in val:
                assert policy.digest(r["path"])==r["sha256"]==split["files"][r["file"]]
                with np.load(r["path"],allow_pickle=False) as f:
                    q,a,rgb=f["q"],f["action"],torch.from_numpy(f["rgb"])
                    assert np.array_equal(a,f["subcommands"][:,-1])
                eps=noise[offset:offset+len(q)]
                z,sec=infer(k,model,q,rgb,eps)
                row=score(int(r["seed"]),name,q,a,z,sec)
                for mask in ("rgb","history"):
                    other,_=infer(k,model,q,rgb,eps,mask)
                    e=np.rad2deg(other[:,0]-z[:,0]).astype(float)
                    row[mask+"_sse"]=float(np.sum(e*e))
                    row[mask+"_jaw_sse"]=float(np.sum(e[:,5]**2))
                # Independent comparison with the deployed, batch-one interface.
                lat=[]
                for i in (0,len(q)//2,len(q)-1):
                    hist=q[np.maximum(i-np.arange(9),0)].astype(np.float32)
                    tic=perf_counter()
                    p=policy.predict(k,{k:model},hist,rgb[i].numpy(),eps[i:i+1],0.)
                    lat.append(perf_counter()-tic)
                    np.testing.assert_allclose(p,z[i,0],rtol=0,atol=1e-4)
                row["single_ms"]=1000*sum(lat)/len(lat)
                rows.append(row)
                offset+=len(q)
            assert offset==11053
            h.write("probe.csv",rows)
            print(name, offset, "verified",flush=True)
    (OUT/"weights.json").write_text(json.dumps(weights,indent=2)+"\n")
    print(mj.__version__,torch.__version__,np.__version__,len(rows),flush=True)


if __name__=="__main__":
    main()
