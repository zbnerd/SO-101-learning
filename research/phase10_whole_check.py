"""Check first and tail batches on the actual mounted cache. No model updates."""
import json
from pathlib import Path
import torch
from phase10_whole_data import setup,Stream
from phase10_rpl_bin import forward,model


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg=json.loads(Path("rpl.json").read_text())
    torch.manual_seed(cfg["seed"])
    jobs,tables,labels,bank=setup(cfg)
    net=model().eval()
    checks=[]
    for stage,table in enumerate(tables):
        for rank in (0,1):
            stream=Stream(jobs,table,rank,labels,bank if not stage else None,cfg["seed"])
            for i in (0,len(stream)-1):
                raw=stream[i]
                a,b=table[1][i]
                n=len(range(a+rank,b,2))*(1 if stage else 4)
                assert tuple(raw["img"].shape)==(n,3,96,128)
                assert torch.equal(raw["batch_idx"],torch.arange(n))
                assert raw["masks"].flatten(1).any(1).all()
                assert all(torch.equal(v,stream[i][k]) for k,v in raw.items()) if not stage and i==0 and rank==0 else True
                loss,parts,_=forward(net,raw)
                assert torch.isfinite(loss) and torch.isfinite(parts).all()
                checks.append(dict(validation=stage,rank=rank,step=i,batch=n))
    meta=dict(verified=True,train=len(tables[0][0]),validation=len(tables[1][0]),checks=checks,
              steps=[len(t[1]) for t in tables],torch=str(torch.__version__),config=cfg,optimizer_steps=0,commands=0)
    Path("/kaggle/working/whole_check.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
