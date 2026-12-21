"""Frozen final-epoch comparison. Only RGB enters the network. No policy or online selection."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
import phase10_rpl_transfer as transfer
import phase10_rpl_bin as real

ROOT=Path("/kaggle/input")
OUT=Path("/kaggle/working")

# Approximate projected outlines read from the separate private 8x8 review panel,
# before seeing any predictions. Image-plane proxy only, no independent human GT.
OUTLINES=[
[(21,58),(48,49),(68,86),(66,95),(23,95)],
[(17,58),(45,49),(68,82),(65,95),(21,95)],
[(17,58),(45,51),(66,88),(62,95),(21,95)],
[(20,57),(46,48),(64,86),(62,95),(22,95)],
[(19,55),(45,47),(61,86),(61,95),(21,95)],
[(18,54),(46,48),(60,87),(59,95),(19,95)],
[(18,57),(45,49),(66,86),(63,95),(21,95)],
[(19,57),(47,48),(63,85),(62,95),(21,95)],
[(18,54),(45,48),(63,86),(61,95),(22,95)],
[(20,55),(46,48),(64,87),(63,95),(22,95)],
[(10,75),(43,60),(69,95),(15,95)],
[(11,74),(44,60),(70,95),(15,95)],
[(11,74),(44,60),(70,95),(15,95)],
[(6,74),(39,60),(67,95),(10,95)],
[(14,72),(46,59),(70,95),(20,95)],
[(10,73),(44,60),(68,95),(15,95)],
[(11,72),(44,59),(66,95),(14,95)],
[(10,75),(42,61),(69,95),(15,95)],
[(7,75),(39,61),(65,95),(12,95)],
[(7,78),(39,62),(69,95),(16,95)],
[(11,74),(44,61),(67,95),(15,95)],
[(10,76),(41,62),(70,95),(16,95)],
[(14,75),(46,61),(75,95),(21,95)],
[(16,75),(46,61),(71,95),(18,95)],
[(12,70),(46,59),(68,95),(16,95)],
[(8,72),(42,59),(63,95),(12,95)],
[(10,72),(43,59),(67,95),(15,95)],
[(13,72),(45,58),(71,95),(18,95)],
[(13,68),(46,58),(66,95),(16,95)],
[(19,62),(45,51),(72,84),(70,95),(28,95)],
[(11,72),(43,58),(71,95),(18,95)],
[(15,71),(46,59),(71,95),(18,95)],
[(13,72),(46,58),(68,95),(17,95)],
[(13,73),(46,60),(71,95),(18,95)],
[(12,74),(45,60),(70,95),(17,95)],
[(14,75),(45,60),(72,95),(18,95)],
[(16,65),(48,58),(64,95),(17,95)],
[(79,88),(108,54),(127,62),(127,95),(80,95)],
[(85,91),(103,52),(127,58),(127,95),(85,95)],
[(86,45),(105,35),(127,48),(127,69),(110,77),(86,56)],
[(97,50),(122,50),(127,60),(127,95),(110,95)],
[(19,55),(44,36),(69,44),(69,54),(46,79),(21,70)],
[(96,38),(117,38),(127,53),(127,77),(109,77)],
[(14,72),(34,38),(56,38),(51,83),(21,83)],
[(102,48),(127,48),(127,95),(115,95)],
[(6,83),(34,46),(55,46),(49,95),(15,95)],
[(98,37),(120,37),(127,49),(127,77),(110,77)],
[(84,43),(105,35),(127,48),(127,66),(111,72),(86,52)],
[(105,49),(127,49),(127,95),(118,95)],
[(16,54),(44,35),(67,43),(67,55),(39,81),(21,73)],
[(99,48),(122,48),(127,54),(127,95),(115,95)],
[(8,89),(34,46),(55,46),(49,95),(12,95)],
[(82,44),(102,37),(127,50),(127,63),(109,71),(83,53)],
[(10,82),(35,45),(56,45),(49,95),(17,95)],
[(17,50),(43,34),(65,42),(65,53),(38,78),(18,69)],
[(82,43),(102,36),(127,48),(127,64),(109,72),(84,53)],
[(81,43),(101,34),(127,47),(127,58),(109,66),(82,55)],
[(20,53),(48,34),(69,42),(69,52),(45,72),(22,65)],
[(100,45),(123,45),(127,52),(127,95),(114,95)],
[(18,53),(46,34),(68,43),(68,53),(42,73),(20,64)],
[(82,84),(105,50),(127,56),(127,95),(84,95)],
[(92,33),(115,33),(127,46),(127,69),(104,69)],
[(84,86),(108,50),(127,57),(127,95),(85,95)],
[(79,85),(107,52),(127,58),(127,95),(82,95)]]


def prepare(cfg):
    archive,=ROOT.rglob("review.npz")
    assert real.hashfile(archive)==cfg["review"] and len(OUTLINES)==64
    with np.load(archive,allow_pickle=False) as z:
        images=z["rgb"]
        ids=set(z["meta"][:,0])
        assert len(images)==len(ids)==64
    p=archive.with_name(real.FILE)
    assert real.hashfile(p)==cfg["real"]
    with np.load(p,allow_pickle=False) as z:
        for split in ("train","validation"):
            assert not ids.intersection(z[split+"_meta"][:,0])
    cases=[]
    for j,(rgb,points) in enumerate(zip(images,OUTLINES,strict=True)):
        mask=np.zeros((96,128),np.uint8)
        cv2.fillPoly(mask,[np.array(points,np.int32)],1)
        cases.append((f"panel-{j+1}","real","proxy","tray",True,rgb,mask.astype(bool)))
    index,=ROOT.rglob("cross.csv")
    assert real.hashfile(index)==cfg["cross"]
    for row in csv.DictReader(index.open()):
        p=index.with_name(row["uid"]+".npz")
        assert real.hashfile(p)==row["sha256"] and row["split"]=="test"
        with np.load(p,allow_pickle=False) as z:
            rgb,mask=transfer.shrink(z["rgb"],z["mask"])
        present=row["present"]=="1"
        assert not mask.any() or present
        cases.append((row["uid"],"sim",row["group"],row["shape"],present,rgb,mask))
    assert len(cases)==len({x[0] for x in cases})==304
    return cases


@torch.no_grad()
def evaluate(model,cases,stage):
    stats=[]
    for j in range(0,len(cases),8):
        items=cases[j:j+8]
        x=torch.from_numpy(np.stack([r[-2] for r in items])).permute(0,3,1,2)
        pred=model(F.interpolate(x.float()/255,size=(384,512),mode="bilinear",align_corners=False))
        masks=torch.from_numpy(np.stack([r[-1] for r in items]))
        ids=torch.where(masks.any(dim=(1,2)))[0]
        gt=dict(masks=masks[ids],batch_idx=ids,cls=torch.zeros_like(ids))
        for item,(truth,guesses) in zip(items,real.score(gt,pred),strict=True):
            uid,domain,group,shape,present,_,mask=item
            kept=[(p,iou) for _,p,iou in guesses if p>=.25]
            confidence,iou=kept[0] if kept else (0.,0.)
            hit=bool(present and iou>=.5)
            stats.append(dict(stage=stage,domain=domain,group=group,shape=shape,uid=uid,
                              present=int(present),mask_px=int(mask.sum()),confidence=confidence,
                              detections=len(kept),top_iou=iou,hit=int(hit),false_alarm=int(not present and bool(kept))))
    return stats


def summarize(rows):
    n=sum(r["present"] for r in rows)
    positives=sum(r["hit"] for r in rows)
    alerts=sum(r["false_alarm"] for r in rows)
    return dict(n=len(rows),positive=n,top1_hits=positives,recall=positives/n if n else None,
                negatives=len(rows)-n,false_alerts=alerts,false_rate=alerts/(len(rows)-n) if len(rows)>n else None)


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    cases=prepare(cfg)
    torch.set_num_threads(2)
    if cfg["version"]==0:
        print("CPU scoring interface only, no trained model")
        result=evaluate(real.model().eval(),cases[:2]+cases[64:66],"io")
        assert len(result)==4
        report=dict(real_panels=64,simulation_pairs=120,forward_io=len(result),trained=False,
                    sources=cfg["sources"],optimizer_steps=0,commands=0)
        (OUT/"interface.json").write_text(json.dumps(report,indent=2))
        return
    all_rows=[]
    digests={}
    metrics={}
    for tag,(_,parent) in transfer.STAGES.items():
        path,=ROOT.rglob("rpl_bin_"+tag+"/final.pt")
        digests[tag]=real.hashfile(path)
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["config"]["stage"]==tag and state["epoch"]==6
        assert state["config"]["sources"]==cfg["train_sources"]
        assert all(state["config"][key]==cfg[key] for key in ("real","sim"))
        if parent:
            assert state["config"]["init_sha256"]==digests[parent]
        net=real.model().eval()
        net.load_state_dict(state["net"],strict=True)
        rows=evaluate(net,cases,tag)
        all_rows+=rows
        metrics[tag]={k:summarize([r for r in rows if k in (r["domain"],r["shape"],r["group"])])
                      for k in ("real","sim","square_bin","round_bin","narrow","cube","bin","both")}
    with (OUT/"field.csv").open("w") as f:
        w=csv.DictWriter(f,all_rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    (OUT/"field.json").write_text(json.dumps(dict(metrics=metrics,sha256=digests,version=cfg["version"]),indent=2))


if __name__=="__main__":
    main()
