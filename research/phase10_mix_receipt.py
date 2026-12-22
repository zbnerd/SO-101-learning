"""Read only saved Kaggle outputs. No model updates or robot commands."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import time
import torch
from phase10_rpl_receipt import digest,snapshot
import phase10_full_shift as shift


def check(root,tag,expected):
    path=root/"progress.json"
    assert digest(path)==expected
    p=json.loads(path.read_text())
    assert p["completed"] and p["step"]==p["total"]==125 and p["epoch"]==1
    assert p["world_size"]==2 and p["rank_samples"]==[1000,1000]
    final=snapshot(root/"final.pt")
    cfg=final["config"]
    assert cfg["kind"]==tag and p["signature"]==sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    assert final["epoch"]==1 and final["step"]==125 and final["metric"]==p["history"][0]["metrics"]
    slots=[]
    for name in ("resume-0.pt","resume-1.pt","best.pt"):
        ck=snapshot(root/name)
        assert ck["config"]==cfg and ck["net"].keys()==final["net"].keys()
        assert all(torch.isfinite(t).all() for t in ck["net"].values())
        if name=="best.pt" or name==Path(p["saved"]).name:
            assert ck["epoch"]==1 and ck["step"]==125
            assert all(torch.equal(t,final["net"][k]) for k,t in ck["net"].items())
        if name=="best.pt":
            assert ck["metric"]==final["metric"]
            continue
        assert ck["signature"]==p["signature"] and ck["step"]==125*ck["epoch"]+ck["cursor"]
        assert ck["log"]==p["history"][:ck["epoch"]] and ck["curve"]==p["curve"][:ck["step"]]
        assert ck["sched"]["last_epoch"]==ck["epoch"] and ck["scaler"]["scale"]>0
        assert len(ck["rng"])==2 and all(len(r)==4 and r[0].numel() and r[1].numel() for r in ck["rng"])
        state=ck["opt"]["state"]
        assert state and all(torch.isfinite(t).all() for row in state.values() for t in row.values() if torch.is_tensor(t))
        slots.append(dict(file=name,step=ck["step"],optimizer_states=len(state),rng_ranks=len(ck["rng"]),
                          scaler=ck["scaler"]["scale"]))
    assert [s["file"] for s in slots if s["step"]==125]==[Path(p["saved"]).name]
    files=["final.pt","best.pt","resume-0.pt","resume-1.pt"]
    log=(root/"train.log").read_text(errors="replace")
    return dict(slots=slots,sha256={f:digest(root/f) for f in files},bytes=sum((root/f).stat().st_size for f in files),
                t4_mentions=log.count("Tesla T4"),ddp="DDP World Size 2" in log)


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    torch.manual_seed(803)
    mode=cfg.get("negative_mode")
    pattern="rpl_negative_*" if mode else "rpl_screen_*"
    folders={p.parent.name[4:]:p.parent for p in shift.field.ROOT.rglob(pattern+"/progress.json")}
    if mode:
        assert mode in ("random","hard") and len(folders)==6
        folders={k:v for k,v in folders.items() if k.startswith(f"negative_{mode}_")}
        assert len(folders)==3 and set(cfg["paired"])==folders.keys()
    elif "repeat_seed" in cfg:
        assert len(folders)==16 and cfg["repeat_seed"] in (804,805)
        folders={k:v for k,v in folders.items() if k.endswith("_s"+str(cfg["repeat_seed"]))}
        assert len(folders)==8
    else:
        assert len(folders)==26
    assert folders.keys()==cfg["progress"].keys()
    receipts={tag:check(root,tag,cfg["progress"][tag]) for tag,root in sorted(folders.items())}
    out=shift.field.OUT
    summary=dict(verified=True,version=cfg["version"],models=receipts,torch=str(torch.__version__),
                 optimizer_steps=0,commands=0,config=cfg)
    (out/"mix_receipt.json").write_text(json.dumps(summary,indent=2))
    cases=shift.cases(cfg)
    real=[x for x in cases if x[1]=="real"]
    assert len(cases)==1024 and len(real)==64 and set(cfg["paired"])<=folders.keys()
    if mode or "repeat_seed" in cfg:
        cases=[x for x in cases if x[1]!="stock"]
        assert len(cases)==544
    rows=[]
    timings={}
    net=shift.model().eval()
    with torch.no_grad():
        for tag,root in sorted(folders.items()):
            net.load_state_dict(snapshot(root/"final.pt")["net"],strict=True)
            items=cases if tag in cfg["paired"] else real
            t=time.monotonic()
            scores=shift.field.evaluate(net,items,tag)
            assert len(scores)==len(items)
            timings[tag]=dict(n=len(items),seconds=time.monotonic()-t)
            rows.extend(scores)
            print(tag,timings[tag],flush=True)
    with (out/"screen_pairs.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out/"timing.json").write_text(json.dumps(timings,indent=2))


if __name__=="__main__":
    main()
