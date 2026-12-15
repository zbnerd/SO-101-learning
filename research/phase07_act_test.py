"""Kaggle CPU. Reproduce locked Validation metrics before opening the four Test episodes."""
import json
from pathlib import Path
import resource
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import phase06_bc_test as bc_test
import phase07_act as act
from phase07_act import chunks, vf

OUT = Path("/kaggle/working/act_test")
RUN = "f3a9bfec153276a41a7062af8c3117bdc539a50ce7440c00d5904b024d7df187"
PRIMARY = "no_cvae"
LOCK = {PRIMARY: [14,14,12], "k8": [14,13,8], "k1": [14,6,14], "state": [6,8,8]}
SEEDS = [43,44,45]


def predict(model, x, images):
    parts = []
    for i in range(0,len(x),64):
        inp = images[i:i+64] if model.views else None
        parts.append(model(x[i:i+64],inp)[0])
    return torch.cat(parts).double().numpy()


def ridge(weights, x):
    return np.stack([x @ weights[f"coef_{j}"].T + weights[f"bias_{j}"] for j in range(6)],axis=1)


def checkpoint(path,key,net,epoch,source,stats):
    ck = torch.load(path.with_name(key+".pt"),map_location="cpu",weights_only=True)
    assert ck["split_sha256"]==vf.SPLIT and ck["check_sha256"]==source["check_sha256"]
    assert ck["epoch"]==epoch==source["runs"][key]["best_epoch"]
    assert f"{ck.get('config',ck.get('name'))}_{ck['seed']}"==key
    for field,value in stats.items():
        torch.testing.assert_close(ck["stats"][field],value,rtol=1e-5,atol=1e-6)
    net.load_state_dict(ck["state_dict"],strict=True)
    return net.eval(),ck["stats"]


def normalize(rgb,stats):
    return (rgb-stats["rgb_mean"])/stats["rgb_sd"]


def test_inputs(known,stats):
    # Preserve the verified Phase 6 camera ordering, then check every native command index.
    x,y,ep,rgb = bc_test.test_data(known,stats)
    root,_,pca,info = chunks.read_input()
    pca.close()
    assert info["fps"]==30 and len(np.unique(ep))==4
    frame = np.concatenate([np.arange(n)*6+12 for n in np.unique(ep,return_counts=True)[1]])
    target,valid,origin = chunks.targets(root,ep,frame,stats["action_sd"].numpy())
    np.testing.assert_allclose(target[:,0],y,atol=1e-10,rtol=0)
    assert valid[:,:6].sum()==2703-4*12
    return x,rgb,(target,valid,origin,ep,frame)


@torch.no_grad()
def main():
    start = perf_counter()
    torch.set_num_threads(2)
    gpu, = chunks.INPUT.rglob("act_gpu.json")
    check, = chunks.INPUT.rglob("act_check.json")
    bc_path, = chunks.INPUT.rglob("bc_gpu.json")
    archive, = chunks.INPUT.rglob("ridge_chunks.npz")
    assert vf.digest(gpu)==RUN and vf.digest(bc_path)==bc_test.RUN
    run = json.loads(gpu.read_text())
    bc_run = json.loads(bc_path.read_text())
    assert run["check_sha256"]==vf.digest(check)
    assert json.loads(check.read_text())["source_sha256"]==vf.digest(Path(act.__file__))
    assert run["seeds"]==SEEDS==bc_run["seeds"] and run["candidate"]==PRIMARY
    assert run["split_sha256"]==bc_run["split_sha256"]==vf.SPLIT
    assert run["chunks_sha256"]==act.CHUNKS and bc_run["baseline_sha256"]==act.bc.BASELINE
    d = act.data(torch.device("cpu"))
    val = ~d["train"]
    x,images = d["x"][val],d["images"][val]
    stats,known = d["stats"],set(d["ep"].tolist())
    val_args = (d["target"][val].double().numpy(),d["valid"][val].numpy(),
                d["origin"][val.numpy()],d["ep"][val.numpy()],d["frame"][val.numpy()])
    gaps,models = {},{}
    for name,epochs in LOCK.items():
        for seed,epoch in zip(SEEDS,epochs,strict=True):
            key = f"{name}_{seed}"
            net,_ = checkpoint(gpu,key,act.ACT(name),epoch,run,stats)
            models[key] = net
            result = chunks.measure(predict(net,x,images),*val_args)
            gaps[key] = abs(result["rmse"]-run["runs"][key]["curve"][epoch-1]["validation"]["rmse"])
    bc_models = {}
    for seed,epoch in zip(SEEDS,bc_test.LOCK[bc_test.PRIMARY],strict=True):
        key = f"{bc_test.PRIMARY}_{seed}"
        net,st = checkpoint(bc_path,key,act.bc.Policy(bc_test.PRIMARY),epoch,bc_run,stats)
        bc_models[key] = net,st
        pred = torch.cat([net(a,b) for a,b in zip(x.split(64),images.split(64),strict=True)]).double().numpy()
        gaps[key] = abs(float(np.sqrt(np.mean((pred-val_args[0][:,0])**2))) -
                        bc_run["runs"][key]["curve"][epoch-1]["val_rmse"])
    with np.load(archive,allow_pickle=False) as w:
        pred = ridge(w,x.double().numpy())
        for k in [1,6]:
            label = "ridge_k1" if k==1 else "ridge_k8"
            gaps[label] = abs(chunks.measure(pred[:,:k],*val_args)["rmse"]-
                              d["report"]["scores"]["validation"][label]["rmse"])
        print("Frozen Validation gaps",gaps,flush=True)
        assert all(np.isfinite(v) and v<1e-4 for v in gaps.values())
        del d,x,images
        tx,rgb,args = test_inputs(known,stats)
        pred = ridge(w,tx)
    x = torch.from_numpy(tx).float()
    def evaluate(p):
        result = chunks.measure(p,*args)
        diff = (chunks.combine(p,*args[2:],False)-args[0][:,:6])[args[1][:,:6]]
        result["joint_raw_rmse"] = (np.sqrt((diff**2).mean(0))*stats["action_sd"].numpy()).tolist()
        return result
    results = {"ridge_repeat":evaluate(pred[:,:1]),"ridge":evaluate(pred)}
    for key,(net,st) in bc_models.items():
        results[key] = evaluate(bc_test.predict(net,st,x,rgb)[:,None,:])
    im = normalize(rgb,stats)
    for key,net in models.items():
        results[key] = evaluate(predict(net,x,im))
    means = {k:results[k] for k in ("ridge_repeat","ridge")}
    for name in [bc_test.PRIMARY,*LOCK]:
        entries = [results[f"{name}_{s}"] for s in SEEDS]
        means[name] = {k:np.mean([e[k] for e in entries],axis=0).tolist() for k in entries[0]}
    report = dict(source_sha256=vf.digest(Path(__file__)),run_sha256=RUN,bc_run_sha256=bc_test.RUN,
                  split_sha256=vf.SPLIT,check_sha256=run["check_sha256"],primary=PRIMARY,seeds=SEEDS,
                  locked=LOCK,bc_epochs=bc_test.LOCK[bc_test.PRIMARY],validation_abs_gaps=gaps,
                  anchors=len(x),commands=int(args[1][:,:6].sum()),test=results,means=means,
                  torch=str(torch.__version__),numpy=np.__version__,seconds_before_plot=perf_counter()-start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"act_test.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for name in ("ridge","history_cnn","k8",PRIMARY):
        for ax,metric in zip(axes,("step_rmse","episode_rmse")):
            ax.plot(means[name][metric],"o-",label=name)
            ax.grid(axis="y",alpha=.25)
    axes[0].set(xlabel="Command offset at 30 Hz",ylabel="Test RMSE",title="Six commands per observation")
    axes[1].set(xticks=range(4),xticklabels=["T1","T2","T3","T4"],title="Test RMSE by demonstration")
    axes[1].legend()
    fig.savefig(OUT/"act_test.png",dpi=145)
    print("Test RMSE",{k:v["rmse"] for k,v in means.items()},flush=True)


if __name__=="__main__":
    main()
