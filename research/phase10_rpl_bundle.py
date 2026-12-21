"""CPU only. Verify private 9u ledgers and export a sensor-only training tensor."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import csv
import json
import time
import numpy as np
from PIL import Image
from phase09_expert import filehash
from phase09_expert_pack import unpack

ROOT=Path("/kaggle/input")
OUT=Path("/kaggle/working")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def eligible(r):
    # FSM sets recontact only on the transition into a contact fault.
    return (r["complete"]==r["strict_complete"]=="1" and r["recontact"] in ("","0")
            and all(r[k]=="0" for k in ("recontacts","wrong","unexpected","drop","collision"))
            and r["reason"] not in ("collision","sticky","overload","unsafe","lost_grip")
            and 0<float(r["peak_pad_n"])<=12)


def category(r):
    if r["complete"]=="1":
        return "physical_success"
    if any(r[k]=="1" for k in ("wrong","collision","drop","recontact","unexpected")):
        return "physical_adverse"
    reason=r["reason"]
    if "budget" in reason or "horizon" in reason:
        return "budget"
    if any(x in reason for x in ("overload","safety","limit","blind_")):
        return "safety_stop"
    if any(x in reason for x in ("ik","tamp","interference","envelope","link")):
        return "planning_rejection"
    return "physical_incomplete" if int(r["steps"]) else "not_executed"


def feature(item,tcp):
    if item is None:
        return np.zeros(12)
    angle=item["orientation"]
    return np.r_[np.asarray(item["position"])-tcp,item["dimensions"],np.sin(angle or 0.),
                 np.cos(angle or 0.),item["confidence"],(item["uncertainty_mm"] or 0.)/1000,
                 int(item["status"]=="visible"),1.]


def packets(sensors):
    events=[json.loads(s) for s in sensors["sensor.jsonl"].splitlines()]
    obs={e["data"]["camera"]:e["data"]["prediction"] for e in events if e["kind"]=="observation"}
    frames=[]
    for evt in events:
        if evt["kind"]!="camera":
            continue
        c=evt["data"]
        i=c["index"]
        rgb=sensors.get(f"sensor/native{i}.npz",{}).get("top")
        if rgb is None or i not in obs or not c["valid"]:
            continue
        raw=sensors[f"sensor/depth{i}.npz"]
        delta=raw["top_ref"]-raw["top"]
        small=Image.fromarray(delta.astype("f")).resize((16,12),Image.Resampling.BOX)
        color=Image.fromarray(rgb).resize((128,96),Image.Resampling.BOX)
        block=[o for o in obs[i] if o["class_name"]=="block"]
        dest=[o for o in obs[i] if o["role"]=="destination"]
        frames.append((c["step"],np.asarray(color).transpose(2,0,1),np.asarray(small).flatten(),
                       block[0] if len(block)==1 else None,dest[0] if len(dest)==1 else None))
    return frames


def windows(ctl,frames):
    # Sensor selection is causal, only targets use future controls and remaining time.
    cmd=ctl["command"]
    n=len(cmd)
    assert n>=32
    for t in np.linspace(0,n-1,32,endpoint=False,dtype=int):
        past=[x for x in frames if x[0]<=20*t]
        if not past:
            raise ValueError("no sensor frame at anchor")
        tick,rgb,depth,cube,dest=past[-1]
        tcp=ctl["tcp"][t]
        stage=ctl["fsm"][t]
        phase=[int(stage==k) for k in ("APPROACH","DESCEND","GRASP","LIFT","TRANSPORT","PLACE")]
        z=np.r_[ctl["q"][t],ctl["v"][t],tcp,ctl["rotation"][t],ctl["margin"][t],
                ctl["time"][t]/30,(20*t-tick)/600, float(cube is not None),float(dest is not None),
                feature(cube,tcp),feature(dest,tcp),phase,depth]
        assert z.shape==(256,) and np.isfinite(z).all()
        knots=np.linspace(t,n-1,8,dtype=int)
        yield dict(rgb=rgb,state=z.astype("f"),target=(cmd[knots]-ctl["q"][t]).astype("f"),
                   duration=np.float32((n-t)/900)),int(t)


def build(cfg):
    seen={}
    report=[]
    tensors=defaultdict(list)
    for name,pins in cfg["runs"].items():
        folder,=[p.parent for p in ROOT.rglob("receipts.csv") if filehash(p)==pins["receipts"]]
        assert filehash(folder/"trials.csv")==pins["trials"]
        trials={x["track"]:x for x in read(folder/"trials.csv")}
        for bill in read(folder/"receipts.csv"):
            r=trials.pop(bill["track"])
            split=r["split"]
            assert split in ("train","validation")
            for field in ("seed","scene","initial"):
                assert seen.setdefault((field,r[field]),split)==split
            base=folder/bill["path"]
            assert filehash(base/"index.json")==bill["index"]
            assert json.loads((base/"index.json").read_text())["sha256"]==bill["payload"]
            sensors={k:v for k,v in unpack(base) if k in ("manifest.json","sensor.jsonl") or k.startswith("sensor/")}
            assert sha256(sensors["manifest.json"]).hexdigest()==bill["manifest"]
            meta=json.loads(sensors["manifest.json"])
            assert meta["complete"] and meta["id"]==base.name and meta["split"]==split
            ctl=sensors["sensor/control.npz"]
            ctrl=sensors["sensor/physics.npz"]["ctrl"]
            n=len(ctrl)
            last=np.minimum(np.arange(0,n,20)+20,n)-1
            assert n==int(bill["samples"])==int(r["steps"]) and len(ctl["q"])==len(last)+1
            assert np.array_equal(ctrl[last],ctl["command"])
            frames=packets(sensors)
            status=category(r)
            expert=eligible(r)
            offset=len(tensors[split+"_state"])
            if expert:
                for row,t in windows(ctl,frames):
                    for k,v in row.items():
                        tensors[split+"_"+k].append(v)
                    tensors[split+"_frame"].append(t)
            report.append(dict(track=r["track"],scene=r["scene"],split=split,
                result=status,reason=r["reason"],strict=r["strict_complete"],physics=n,commands=len(last),
                packets=len(frames),expert=int(expert),offset=offset,anchors=len(tensors[split+"_state"])-offset))
            print(len(report),r["track"],status,len(frames),expert,flush=True)
        assert not trials
    with (OUT/"paths.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=report[0])
        w.writeheader()
        w.writerows(report)
    np.savez_compressed(OUT/"routes.npz",**{k:np.stack(v) for k,v in tensors.items()})
    return report


def main():
    import torch
    import phase10_rpl_routes as api
    torch.set_num_threads(2)
    cfg=json.loads(Path("rpl.json").read_text())
    records=build(cfg)
    api.ROOT=ROOT
    path=OUT/"routes.npz"
    # Exercise exactly the GPU loader on this CPU output without mounting it.
    from unittest.mock import patch
    with patch.object(api,"ROOT",OUT):
        train,val=api.data(filehash(path))
    assert len(train)*len(val)>0 and len(train)%2==len(val)%2==0
    stats={}
    for mode in api.MODES:
        torch.manual_seed(803)
        api.configure(dict(cfg,kind=mode))
        net=api.model()
        batch=api.collate(train[:4])
        loss,_,_=api.forward(net,batch)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        net.eval()
        start=time.perf_counter()
        with torch.no_grad():
            data=api.collate(val[:4])
            check,_,pred=api.forward(net,data)
            assert torch.isfinite(check) and pred[0].shape[2:]==(8,6)
            stats[mode]=dict(trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                 shape=list(pred[0].shape),validation_io=api.report(api.score(data,pred)),
                 four_ms=1000*(time.perf_counter()-start))
        print(mode,stats[mode],flush=True)
    result=dict(verified=True,runs=cfg["runs"],experts=sum(r["expert"] for r in records),attempts=len(records),
                physics=sum(r["physics"] for r in records),train=len(train),validation=len(val),optimizer_steps=0,
                index=filehash(path),bytes=path.stat().st_size,models=stats,torch=str(torch.__version__))
    (OUT/"paths.json").write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
