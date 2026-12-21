"""Kaggle CPU shape and indexing check on the exact split, with no weight updates."""
from pathlib import Path
import json
import torch
from phase10_action_data import read,batches,move
from phase10_action_models import Policies,KEYS


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    t,views,stats,tables=read(cfg)
    model=Policies(cfg,len(t["vocab"]),stats).eval()
    records=[]
    with torch.no_grad():
        for s,table in enumerate(tables):
            rows,bounds,eps=table
            cursor=len(bounds)-1
            size=[]
            for rank in (0,1):
                batch,weak=move(next(iter(batches(t,views,stats,table,rank,cursor,803))),"cpu")
                loss=model(*batch)
                actions=model.actions(*batch[:-1],803)
                assert loss.shape==(len(weak),4) and torch.isfinite(loss).all()
                for key,y in actions.items():
                    assert y.shape==(len(weak),8 if key in ("act","diffusion") else 1,6)
                    assert torch.isfinite(y).all()
                size.append(len(weak))
            assert sum(size)==bounds[-1][1]-bounds[-1][0]
            records.append(dict(windows=len(rows),steps=len(bounds),episodes=eps[-1],tail=size,
                                candidates=int(rows[:,4].sum()),both=int(views[rows[:,1]].all(1).sum()),
                                neither=int((~views[rows[:,1]].any(1)).sum())))
    info=dict(verified=True,sources=cfg["sources"],metrics=records,optimizer_steps=0,models=list(KEYS),
              mode=cfg["mode"],test_windows=0)
    Path("/kaggle/working/actions.json").write_text(json.dumps(info,indent=2))
    print(records,flush=True)


if __name__=="__main__":
    main()
