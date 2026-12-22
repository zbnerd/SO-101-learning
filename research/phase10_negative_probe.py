"""Read-only 2x2 diagnostic. Exchange only archived BN statistics in temporary CPU copies."""
from pathlib import Path
import csv
import json
import time
import torch
import phase10_full_shift as shift
from phase10_rpl_receipt import snapshot,digest

SUFFIX=(".running_mean",".running_var",".num_batches_tracked")


def combine(weights,stats):
    if weights.keys()!=stats.keys() or not any(k.endswith(".running_mean") for k in stats):
        raise ValueError("Incompatible state dictionaries")
    return {k:(stats[k] if k.endswith(SUFFIX) else v) for k,v in weights.items()}


@torch.no_grad()
def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    torch.manual_seed(803)
    items=[x for x in shift.cases(cfg) if x[1]!="stock"]
    assert len(items)==544
    net=shift.model().eval()
    rows=[]
    logs={}
    for tag,signature in cfg["progress"].items():
        path,=shift.field.ROOT.rglob(f"rpl_{tag}/progress.json")
        assert digest(path)==signature
        progress=json.loads(path.read_text())
        files={120:path.with_name("resume-0.pt"),125:path.with_name("resume-1.pt")}
        assert files[125].name==Path(progress["saved"]).name
        states={}
        for step,f in files.items():
            ck=snapshot(f)
            assert ck["step"]==step and ck["signature"]==progress["signature"]
            states[step]=ck["net"]
        bn=[k for k in states[120] if k.endswith(SUFFIX)]
        assert all(torch.isfinite(v).all() for s in states.values() for v in s.values())
        assert any(not torch.equal(states[120][k],states[125][k]) for k in bn)
        logs[tag]=dict(sha256={f.name:digest(f) for f in files.values()},buffers=len(bn),seconds={})
        # The unchanged final network was already evaluated in the two receipt notebooks.
        for w,b in ((120,120),(125,120),(120,125)):
            key=f"{tag}_w{w}_b{b}"
            net.load_state_dict(combine(states[w],states[b]),strict=True)
            start=time.monotonic()
            rows.extend(shift.field.evaluate(net,items,key))
            logs[tag]["seconds"][key]=time.monotonic()-start
            print(key,logs[tag]["seconds"][key],flush=True)
    assert len(rows)==3264
    with (shift.field.OUT/"probe.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report=dict(config=cfg,logs=logs,commands=0,optimizer_steps=0,torch=str(torch.__version__))
    (shift.field.OUT/"probe.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
