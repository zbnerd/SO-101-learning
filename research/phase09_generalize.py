"""Frozen RGB grids vs. depth on new calibrated scenes. No optimiser or Test selection."""
import json
import resource
from time import perf_counter

import numpy as np
import torch
import phase09_multiyolo as y
from phase09_reobserve import Table, h, scene, policy
from phase09_multiscore import ins, cat, metrics

MODELS = ("grid","transfer")


def suppress(pred, limit):
    if limit == .45:
        return pred
    kept = []
    for p in pred:
        if not any(k[5]==p[5] and metrics.iou(p[:4],k[None,:4])[0]>limit for k in kept):
            kept.append(p)
    return np.asarray(kept).reshape(-1,6)


def load(name):
    path, = h.INPUT.rglob(name+".pt")
    meta = json.loads(path.with_name("grid.json").read_text())
    assert h.digest(path)==meta[name]["sha"]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["classes"])==list(cat.NAMES)
    net = y.MultiGrid(len(cat.NAMES), None if name=="grid" else y.backbone())
    net.load_state_dict(ckpt["weights"])
    return net.eval(),path.stat().st_size


def tune(net, images, labels, name, sweeps):
    predictions = [p for x in torch.from_numpy(images).split(12) for p in y.decode(net(x))]
    for limit in (.45,.25):
        filtered = [suppress(p,limit) for p in predictions]
        scores = [metrics.matches(labels,filtered,c) for c in range(len(cat.NAMES))]
        for t in (.05,.10,.20,.35):
            stats = [metrics.scores(s,t) for s in scores]
            sweeps.append(dict(model=name,nms=limit,threshold=t,
                               **{k:np.mean([s[k] for s in stats]) for k in ("precision","recall","f1","ap50")}))
    return max(sweeps[-8:],key=lambda x:x["f1"])


def spectacles(t, version):
    # Render-only proxies. No contact dynamics or mesh claims.
    for side,sign in zip("ab",(-1,1)):
        temple = t.m.geom(side+"temple")
        if version=="open":
            temple.size[:] = [.046,.003,.005]
            temple.pos[:] = [.034,sign*.057,-.007]
        if version in ("round","dark"):
            g = t.m.geom(side+"lens")
            t.m.geom_type[g.id] = int(t.mj.mjtGeom.mjGEOM_CYLINDER)
            g.size[:] = [.022,.003,0]
            for part in ("rim0","rim1","bar0","bar1"):
                t.m.geom(side+part).size[:] = [.001]*3
            if version=="dark":
                t.m.geom_matid[g.id] = -1
                g.rgba[:] = [.045,.05,.055,1.]
    t.mj.mj_forward(t.m,t.d)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    val, _, labels = y.score.data("validation")
    sizes, sweeps, locked = [], [], {}
    for split, records in (("train",y.score.data("train")[2]),("validation",labels)):
        for c,name in enumerate(cat.NAMES):
            px = [o["pixels"] for row in records for o in row["gt"] if o["cls"]==c]
            sizes.append(dict(split=split,name=name,count=len(px),median_px=np.median(px)))
    nets = {k:load(k) for k in MODELS}
    for k in MODELS:
        locked[k]=tune(nets[k][0],val,labels,k,sweeps)
    h.write("grid_sweep.csv",sweeps)
    h.write("train_counts.csv",sizes)
    tree,_,threshold = policy.load()
    t, scores = Table(), y.score.Scores()
    types = t.m.geom_type.copy()
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        for j,(kind,n) in enumerate((("placement",68),("shape",36),("unknown",24),("clutter",34))):
            rows, features = [], []
            keys = ("depth", *MODELS, "grid_locked", "transfer_locked")
            pred, timing = ({k:[] for k in keys} for _ in range(2))
            for i in range(n):
                seed = 1850000+j*1000+i
                rng = np.random.default_rng(seed)
                t.m.geom_type[:] = types
                t.configure(seed,True)
                _,ref,_ = t.capture(r)
                shape = ("mug","flask","capped_pen","round","open","dark")[i%6]
                name = cat.OBJECTS[i%len(cat.OBJECTS)]
                if kind=="shape":
                    name = shape if shape in cat.VARIANTS else "glasses"
                if kind=="unknown":
                    name = cat.UNKNOWN[i%2]
                xy = np.array([.185,.15*(-1)**i])+rng.uniform(-.025,.025,2)
                layout = [scene.prop(name,xy,rng.integers(7),rng.uniform(-3,3),rng.uniform(.89,1.12),
                                     rng.choice(["cloth","gloss"]))]
                if kind=="clutter":
                    other = "second_block" if i%2 else "second_can"
                    layout.append(scene.prop(other,xy+[.03,.007],layout[0]["color"]))
                if kind!="unknown":
                    layout.append(scene.prop(cat.DESTS[(i//2)%2],[.17,-xy[1]],rng.integers(7)))
                t.place(layout)
                if kind=="shape" and name=="glasses":
                    spectacles(t,shape)
                rgb,z,cam,ids = scene.four.sense(t.mj,t.m,t.d,t.opts,r,"top",True)
                rows.append(dict(kind=kind,seed=seed,count=len(layout),gt=t.labels(ids,layout),
                                 intensity=t.intensity,shadows=t.shadows))
                tick=perf_counter()
                f = ins.extract(None,z,None,ref,cam)
                pred["depth"].append(ins.classify(tree,f))
                timing["depth"].append((perf_counter()-tick)*1000)
                for obj in f:
                    a,b,c,d = obj["box"]
                    obj["crop"] = obj["mask"][b:d,a:c]
                features.append(f)
                for k in MODELS:
                    tick=perf_counter()
                    raw = y.decode(nets[k][0](torch.from_numpy(rgb[None].copy())))[0]
                    pred[k].append(raw)
                    timing[k].append((perf_counter()-tick)*1000)
                    pred[k+"_locked"].append(suppress(raw,locked[k]["nms"]))
                    timing[k+"_locked"].append((perf_counter()-tick)*1000)
            for k in keys:
                if k=="depth" and kind!="unknown":
                    scores.add(k,rows,pred[k],threshold,timing[k],next(h.INPUT.rglob("depth.joblib")).stat().st_size,features)
                elif kind!="unknown":
                    b = k.split("_")[0]
                    scores.add(k,rows,pred[k],.2 if b==k else locked[b]["threshold"],timing[k],nets[b][1])
                else:
                    for row,p in zip(rows,pred[k]):
                        cutoff = threshold if k=="depth" else .2 if k in MODELS else locked[k.split("_")[0]]["threshold"]
                        sizes.append(dict(split="unknown",name=k,count=sum(int(i is not None and j is not None)
                                     for i,j in y.score.assign(p,row["gt"],cutoff)),seed=row["seed"]))
            print(kind,flush=True)
    scores.write("fresh")
    h.write("support_counts.csv",sizes)
    (h.OUT/"grid_lock.json").write_text(json.dumps(dict(locked=locked,torch=torch.__version__,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))


if __name__=="__main__":
    main()
