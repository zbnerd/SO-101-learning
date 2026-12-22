"""Frozen presence vote. The selector only receives three scalar confidences."""


def vote(confidences):
    if len(confidences)!=3:
        raise ValueError("Three frozen models required")
    if sum(p>=.25 for p in confidences)<2:
        return None
    return max(range(len(confidences)),key=confidences.__getitem__)


def main():
    from pathlib import Path
    from hashlib import sha256
    import csv
    import json
    import time
    import numpy as np
    import torch
    import phase10_rpl_field as field
    from phase10_rpl_bin import hashfile,model
    torch.set_num_threads(2)
    torch.manual_seed(803)
    cfg=json.loads(Path("rpl.json").read_text())
    path,=field.ROOT.rglob("panel.csv")
    assert hashfile(path)==cfg["panel"]
    cases=[]
    for row in csv.DictReader(path.open()):
        rgb,mask=[np.load(path.parent/k/(row["uid"]+".npz"),allow_pickle=False)["data"] for k in ("sensor","truth")]
        assert sha256(rgb).hexdigest()==row["rgb_hash"] and sha256(mask).hexdigest()==row["mask_hash"]
        assert bool(mask.any())==bool(int(row["present"]))
        cases.append((row["uid"],"confirmation",row["group"],row["shape"],bool(mask.any()),rgb,mask))
    assert len(cases)==240
    models=list(cfg["weights"])
    assert models==["E","screen_common_025_1","screen_common_025_1_s804","screen_common_025_1_s805"]
    timings={}
    predictions={}
    net=model().eval()
    with torch.no_grad():
        for name in models:
            folder="rpl_bin_E" if name=="E" else "rpl_"+name
            path,=field.ROOT.rglob(folder+"/final.pt")
            assert hashfile(path)==cfg["weights"][name]
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["net"],strict=True)
            start=time.monotonic()
            predictions[name]=field.evaluate(net,cases,name)
            timings[name]=time.monotonic()-start
    rows=[]
    for entry in zip(*predictions.values(),strict=True):
        assert len({r["uid"] for r in entry})==1
        i=vote([r["confidence"] for r in entry[1:]])
        picked="" if i is None else models[1+i]
        for r in entry:
            rows.append(dict(r,selected=picked))
    with (field.OUT/"vote.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    info=dict(config=cfg,seconds=timings,torch=str(torch.__version__),commands=0,optimizer_steps=0)
    (field.OUT/"vote.json").write_text(json.dumps(info,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
