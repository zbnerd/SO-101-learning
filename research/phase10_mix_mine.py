"""Mine Train-only negatives using fixed 803 weights. Score the actual matched draws."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import phase10_mix_data as mix
import phase10_mix_negative as neg

OUT=Path("/kaggle/working")


@torch.no_grad()
def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.manual_seed(803)
    torch.set_num_threads(2)
    model=mix.bin.model().eval()
    path=OUT/"negative_scores.csv"
    if cfg.get("recovered"):
        assert mix.hashfile(path)==cfg["recovered"]
        with path.open() as f:
            scores={r["uid"]:float(r["confidence"]) for r in csv.DictReader(f)}
        assert len(scores)==2000
    else:
        source,=mix.ROOT.rglob("rpl_screen_common_025_1/final.pt")
        assert mix.hashfile(source)==cfg["miner"]
        model.load_state_dict(torch.load(source,map_location="cpu",weights_only=True)["net"],strict=True)
        items=neg.read_absent(mix.ROOT,cfg["absent"])
        keys=sorted(items)
        scores={}
        for i in range(0,len(keys),8):
            ids=keys[i:i+8]
            batch=mix.collate([items[k] for k in ids])
            x=torch.nn.functional.interpolate(batch["img"].float()/255,size=(384,512),mode="bilinear",align_corners=False)
            for uid,(truth,guesses) in zip(ids,mix.score(batch,model(x)),strict=True):
                assert not truth
                scores[uid]=max((p for _,p,_ in guesses),default=0.)
        with path.open("x",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["uid","confidence"])
            w.writerows(scores.items())
    cfg["scores"]=mix.hashfile(path)
    archive,=mix.ROOT.rglob("screen.npz")
    bank,=mix.ROOT.rglob("bank.csv")
    assert mix.hashfile(archive)==cfg["index"] and mix.hashfile(bank)==cfg["bank"]
    pairs=mix.paired_renderings(bank)
    with np.load(archive,allow_pickle=False) as a:
        meta=a["meta"]
    real=list(map(tuple,meta[meta[:,2]==0,3:]))
    plans=[]
    for spec in neg.trials():
        draw=dict(mix.exposures(real,pairs,spec["seed"]))[25].reshape(-1,2)
        choices=neg.selection(draw,pairs,scores,spec)
        order=torch.randperm(2000,generator=torch.Generator().manual_seed(spec["seed"])).tolist()
        maximum=max(sum(j in choices for j in order[i+rank:i+16:2]) for i in range(0,2000,16) for rank in (0,1))
        assert maximum<8
        plans.append(dict(**spec,negatives=len(choices),alerts=sum(scores[x]>=.25 for x in choices.values()),
                          max_per_rank_batch=maximum))
    mix.configure(dict(cfg,cpu_check=True,**spec))
    tr,va=mix.data(cfg["index"])
    assert (len(tr),len(va))==(2000,1175)
    examples=[next(x for x in tr if len(x[1]))]+[x for x in tr if not len(x[1])][:7]
    loss,parts,_=mix.forward(model,mix.collate(examples))
    assert torch.isfinite(loss) and torch.isfinite(parts).all()
    info=dict(verified=True,optimizer_steps=0,commands=0,train=len(scores),alerts=sum(x>=.25 for x in scores.values()),
              plans=plans,config=cfg,torch=str(torch.__version__))
    (OUT/"mining.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
