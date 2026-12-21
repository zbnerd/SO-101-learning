"""Check real, simulated and absent input shapes and both initializations without updates."""
from pathlib import Path
import json
import torch
import phase10_mix_data as mix


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    seen=[]
    with torch.no_grad():
        for spec in mix.trials():
            if spec["ratio"]!=75 or spec["dr"]!=int(spec["init"]=="full"):
                continue
            mix.configure(dict(cfg,**spec))
            tr,va=mix.data(cfg["index"])
            assert (len(tr),len(va))==(2000,1175)
            net=mix.model().eval()
            for items in (tr[:8],va[:8:2],va[480:488],va[-3:]):
                batch=mix.collate(items)
                loss,parts,pred=mix.forward(net,batch)
                assert torch.isfinite(loss) and torch.isfinite(parts).all()
                scored=mix.score(batch,pred)
                assert len(scored)==len(items)
            seen.append(spec["kind"])
    assert len(seen)==2
    result=dict(checked=seen,verified=True,optimizer_steps=0,config=cfg,torch=str(torch.__version__))
    Path("/kaggle/working/inputs.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
