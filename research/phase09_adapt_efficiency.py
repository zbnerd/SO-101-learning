"""9r-e, 48 updates only. Distinct seeds and covered nested episodes, no GPU or Test."""
import json
from time import perf_counter

import numpy as np
import torch

from phase09_adapt import h, source, initialize, models, metrics, save, policy, UPDATES, BATCH
from phase09_adapt_design import covered, SEEDS
from phase09_adapt_prefix import subsets
from phase09_adapt_probe import ablate
from phase09_adapt_selection import WINNER, TRANSFER


def teach(net,k,d,seed,stream):
    lr = models.CONFIG["video"][k][2]
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    torch.manual_seed(seed)
    net.train()
    loss = []
    for rows in stream:
        opt.zero_grad(set_to_none=True)
        value = models.losses(net,k,d,rows).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        loss.append(value.item())
    return loss


def fk(scene,x):
    mj,cal,m,qa,ua,lo,hi = scene
    d = mj.MjData(m)
    pads = [m.geom(n).id for n in ("left_pad","right_pad")]
    xyz,rot = [],[]
    for q in x:
        d.qpos[qa] = q
        mj.mj_fwdPosition(m,d)
        xyz.append(d.geom_xpos[pads].mean(0))
        rot.append(d.body("gripper").xmat.copy())
    return np.array(xyz),np.array(rot)


@torch.no_grad()
def probe(net,d,ix,scene):
    p = torch.cat([models.predict(net,WINNER,d,b,d["stats"]) for b in ix.split(48)])
    q = (d["q"][ix]+p).numpy()
    a = d["a"][ix].numpy()
    ref,r = fk(scene,a)
    val,v = fk(scene,q)
    angles = np.arccos(np.clip(((r*v).sum(1)-1)*.5,-1,1))
    lo,hi = scene[-2:]
    return dict(tcp_mm=1000*np.linalg.norm(ref-val,axis=1).mean(),
                orientation_deg=np.rad2deg(angles).mean(),
                limits=int(((q<lo)|(q>hi)).any(axis=1).sum()),fk_n=len(ix))


def main():
    torch.set_num_threads(3)
    info = dict(batch=BATCH,updates=UPDATES,winner=WINNER,methods=TRANSFER,
                validation_stride=16,seeds=SEEDS,split={},torch=str(torch.__version__),
                numpy=np.__version__)
    checkpoint = source(WINNER)[0].state_dict()
    rows,losses,probes = [],[],[]
    mj,cal,*_ = policy.replay.scene(False)
    manifest, = policy.INPUT.rglob("scene_check.json")
    arm = policy.obj.build(mj,manifest.with_name("sim_assets"))
    scene = mj,cal,arm,*policy.sim.indices(mj,arm)
    start = perf_counter()
    for n,d,split in subsets("cpu"):
        info["split"][n] = split
        end = torch.where(d["left"][d["train"]]==0)[0].numpy()
        assert len(end)==n
        for seed in SEEDS:
            stream = torch.from_numpy(covered(end,seed,UPDATES*BATCH)).reshape(UPDATES,BATCH)
            assert len(np.unique(np.searchsorted(end,stream.numpy())))==n
            stream_hash = __import__("hashlib").sha256(stream.numpy().tobytes()).hexdigest()
            for mode in ("scratch",TRANSFER[WINNER]):
                tic = perf_counter()
                model,meta = initialize(WINNER,mode,checkpoint,seed)
                curve = teach(model,WINNER,d,seed,stream)
                seconds = perf_counter()-tic
                ix = d["val"][::16]
                score = metrics(model,WINNER,d,ix,d["stats"])
                label = WINNER+"_"+mode+"_"+str(n)+"_"+str(seed)
                record = dict(kind=WINNER,mode=mode,seed=seed,size=n,fit_s=seconds,
                              samples=stream.numel(),seen=len(torch.unique(stream)),
                              stream=stream_hash,**meta,**score,**probe(model,d,ix[::4],scene))
                record["sha256"] = save(model,WINNER,split,d["stats"],dict(
                    kind=WINNER,mode=mode,size=n,seed=seed),h.OUT/(label+".pt"))
                if n==5 and seed==SEEDS[0]:
                    probes.extend(ablate(model,WINNER,mode,d))
                    h.write("prefix_probe.csv",probes)
                rows.append(record)
                losses.extend(dict(name=label,step=j+1,loss=loss) for j,loss in enumerate(curve))
                print("prefix",label,score,flush=True)
                h.write("prefix.csv",rows)
                h.write("loss.csv",losses)
                info["seconds"] = perf_counter()-start
                (h.OUT/"prefix.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
