"""Kaggle CPU only. Compare frozen multi-step commands and causal references on Validation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
from phase10_action_data import read,move
from phase10_action_models import Policies,KEYS
from phase10_full_cache import tiles,pinned
from phase10_full_commands import features
from phase10_full_label import identity


def panel(rows):
    # Fixed quantiles within each validation demonstration, independently of predictions.
    _,offsets=np.unique(rows[:,3],return_index=True)
    assert np.all(np.diff(offsets)>0)
    return np.concatenate([block[np.linspace(0,len(block)-1,min(4,len(block)),dtype=int)]
                           for block in np.split(rows,offsets[1:])])


def frames(t,rows):
    def sample(part):
        job=t["jobs"][int(part[0,0])]
        loc=part[:,2]
        need=np.zeros(job[3],bool)
        need[loc]=True
        frames=np.zeros((len(loc),2,96,128,3),np.uint8)
        for a,tile in tiles(job,need):
            use=np.flatnonzero((loc>=a)&(loc<a+len(tile)))
            frames[use]=tile[loc[use]-a]
        return frames
    parts=np.split(rows,np.flatnonzero(np.diff(rows[:,0]))+1)
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(sample,parts)))


def measures(errors):
    assert errors.ndim==3 and errors.shape[-1]==6 and np.isfinite(errors).all()
    return dict(n=len(errors),first=float(errors[:,0].mean()),mean=float(errors.mean()),
                horizons=errors.mean((0,2)).tolist(),first_by_axis=errors[:,0].mean(0).tolist())


@torch.no_grad()
def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    t,views,stats,tables=read(cfg)
    all_rows=tables[1][0]
    assert len(all_rows)==243613 and all_rows[:,4].sum()==36603
    assert (t["group"][all_rows[:,3]]==1).all()
    model=Policies(cfg,len(t["vocab"]),stats).eval()
    for key in KEYS:
        file=key+"-final.pt"
        ck=torch.load(pinned(file,cfg["exports"][file]),map_location="cpu",weights_only=True)
        assert ck["kind"]==key and identity(ck["config"])==cfg["signature"]
        assert all(torch.equal(torch.as_tensor(v),ck["stats"][k]) for k,v in stats.items())
        model.networks[key].load_state_dict(ck["net"],strict=True)
    ids=all_rows[:,1]
    # Previous action is available in a log but is not an input to the four policies.
    baselines={}
    for name,command in (("hold_q",t["q"][ids]),("last_command",t["a"][ids-1])):
        err=np.abs(command[:,None].astype(float)-t["a"][ids,None])
        baselines[name]=dict(all=measures(err),proxy=measures(err[all_rows[:,4].astype(bool)]))
    rows=panel(all_rows)
    rgb=frames(t,rows)
    ids=rows[:,1]
    assert len(np.unique(ids))==len(ids) and len(np.unique(rows[:,3]))==437
    rgb[~views[ids]]=0
    assert np.array_equal(rgb.any((2,3,4)),views[ids])
    x,y=features(t,ids)
    preds={k:[] for k in KEYS}
    for i in range(0,len(rows),32):
        sl=slice(i,i+32)
        b=dict(rgb=rgb[sl],x=(x[sl]-stats["mean"])/stats["sd"],
               tasks=t["tid"][ids[sl]].astype(np.int64),y=y[sl]/stats["action_sd"],
               views=views[ids[sl]],candidate=rows[sl,4].astype(bool))
        batch,_=move({k:torch.from_numpy(v) for k,v in b.items()},"cpu")
        for name,pred in model.actions(*batch[:-1],cfg["seed"]+i).items():
            preds[name].append(pred.numpy()*stats["action_sd"])
    errors={k:measures(np.abs(np.concatenate(v)-y[:,:v[0].shape[1]])) for k,v in preds.items()}
    errors["hold_q"]=measures(np.abs(y))
    errors["last_command"]=measures(np.abs(t["a"][ids-1,None]-t["q"][ids,None]-y))
    result=dict(validation=baselines,panel=errors,episodes=437,signature=cfg["signature"],
                exports=cfg["exports"],seed=cfg["seed"],commands=0,optimizer_steps=0,
                torch=str(torch.__version__),numpy=np.__version__)
    Path("/kaggle/working/horizon.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
