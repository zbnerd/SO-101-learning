"""Kaggle CPU. Provisional plastic-bin footprint labels from Train, never simulator labels."""
from collections import Counter
import csv
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw
from phase10_rpl_bin import hashfile,FILE,verify

O=Path("/kaggle/working")
# One-indexed panels of the pinned 8 x 8 Train-only diagnostic. Approximate, clipped
# projected outlines in native x,y pixel coordinates, including the transparent opening.
PROPOSALS={
 1:[(21,59),(48,49),(69,86),(67,95),(24,95)],
 2:[(17,58),(44,48),(68,82),(65,95),(21,95)],
 4:[(19,57),(46,49),(64,88),(61,95),(23,95)],
 7:[(16,57),(44,49),(67,83),(65,95),(19,95)],
 9:[(18,55),(46,48),(64,88),(63,95),(20,95)],
 10:[(11,74),(43,60),(66,95),(15,95)],
 14:[(12,74),(43,60),(66,95),(16,95)],
 17:[(11,73),(44,60),(67,95),(14,95)],
 20:[(12,74),(44,61),(68,95),(16,95)],
 27:[(7,72),(39,58),(65,95),(13,95)],
 28:[(14,62),(44,52),(75,87),(72,95),(21,95)],
 29:[(15,65),(47,55),(71,95),(20,95)],
 31:[(6,72),(37,57),(70,95),(12,95)],
 35:[(15,72),(45,57),(68,95),(20,95)],
 37:[(15,64),(47,57),(69,95),(20,95)],
 38:[(41,60),(99,76),(96,95),(23,95),(24,81)],
 39:[(89,42),(114,42),(127,59),(127,90),(96,90)],
 40:[(96,42),(120,42),(127,54),(127,88),(109,88)],
 43:[(99,43),(122,43),(127,50),(127,87),(112,87)],
 44:[(82,43),(101,36),(127,49),(127,69),(110,77),(82,56)],
 47:[(109,54),(127,60),(127,95),(92,95)],
 48:[(0,49),(29,33),(58,43),(56,55),(26,84),(0,76)],
 49:[(102,38),(126,38),(127,78),(113,78)],
 51:[(96,42),(123,42),(127,50),(127,86),(109,86)],
 52:[(99,43),(123,43),(127,51),(127,85),(109,85)],
 53:[(38,43),(58,43),(55,87),(17,87)],
 54:[(98,42),(120,42),(127,54),(127,83),(110,83)],
 55:[(37,42),(58,42),(51,88),(12,88)],
 56:[(31,42),(53,42),(46,90),(7,90)],
 57:[(32,42),(53,42),(47,89),(8,89)],
 59:[(18,54),(48,35),(70,43),(69,53),(39,79),(22,68)],
 60:[(79,44),(101,36),(127,49),(127,69),(109,77),(80,57)],
 62:[(92,36),(113,35),(127,52),(127,76),(108,76)],
 63:[(94,31),(115,31),(127,46),(127,65),(104,65)],
 64:[(83,33),(102,31),(127,41),(127,61),(111,68),(88,55)]
}


def edge(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.stack([cv2.Sobel(gray,-1,i,1-i,ksize=3) for i in (0,1)],axis=-1)


def footprint(poly):
    mask=np.zeros((96,128),np.uint8)
    cv2.fillPoly(mask,[np.asarray(poly,np.int32)],1)
    return mask.astype(bool)


def templates(rgb):
    result=[]
    indices=np.linspace(0,len(rgb)-1,64,dtype=int)
    for panel,points in PROPOSALS.items():
        img=rgb[indices[panel-1]]
        mask=footprint(points)
        y,x=np.nonzero(mask)
        box=np.s_[max(y.min()-2,0):y.max()+3,max(x.min()-2,0):x.max()+3]
        field=edge(img)[box].copy()
        field[~cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))[box].astype(bool)]=0
        result.append((panel,field,mask,box))
    return result


def choose(image,bank):
    field=edge(image)
    best=None
    for panel,pattern,mask,box in bank:
        area=field[max(0,box[0].start-4):box[0].stop+4,max(0,box[1].start-4):box[1].stop+4]
        _,score,_,(xx,yy)=cv2.minMaxLoc(cv2.matchTemplate(area,pattern,cv2.TM_CCORR_NORMED))
        if best is None or score>best[0]:
            dx=xx-min(4,box[1].start)
            dy=yy-min(4,box[0].start)
            best=(score,panel,mask,dx,dy)
    score,panel,mask,dx,dy=best
    moved=cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),(128,96))
    return score,panel,moved.astype(bool)


def chart(path,images,masks=None):
    plot=Image.new("RGB",(8*130,8*110))
    draw=ImageDraw.Draw(plot)
    for j,i in enumerate(np.linspace(0,len(images)-1,64,dtype=int)):
        x,y=(j%8)*130,(j//8)*110
        img=images[i].copy()
        if masks is not None:
            contours,_=cv2.findContours(masks[i].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img,contours,-1,(10,255,20),1)
        plot.paste(Image.fromarray(img),(x,y))
        draw.text((x+2,y+96),f"Panel {j+1}",fill="white")
    plot.save(path)


def main():
    t0=time.monotonic()
    cfg=json.loads(Path("rpl.json").read_text())
    root,=Path("/kaggle/input").rglob("sample.json")
    assert hashfile(root)==cfg["sample"]
    info=json.loads(root.read_text())
    path=root.with_name("tasks.json")
    assert hashfile(path)==info["vocab"]
    vocab=json.loads(path.read_text())
    stats={}
    pack={}
    for split in ("train","validation"):
        path=root.with_name(split+"_rgb.npz")
        assert hashfile(path)==info["stats"][split]["sha256"]
        with np.load(path,allow_pickle=False) as z:
            meta=z["meta"]
            use=np.array([v==0 and "plastic bin" in vocab[str(k)].lower() for _,_,v,k in meta])
            rgb=z["rgb"][use]
            meta=meta[use]
        if split=="train":
            bank=templates(rgb)
        else:
            # Reserve a uniformly spaced, unfiltered episode sample for separate blind annotation.
            _,first=np.unique(meta[:,0],return_index=True)
            idx=first[np.linspace(0,len(first)-1,64,dtype=int)]
            assert len(np.unique(meta[idx,0]))==64
            chart(O/"review_chart.png",rgb[idx])
            np.savez_compressed(O/"review.npz",rgb=rgb[idx],meta=meta[idx])
            keep=~np.isin(meta[:,0],meta[idx,0])
            rgb,meta=rgb[keep],meta[keep]
        choices=[choose(i,bank) for i in rgb]
        keep=np.flatnonzero([score>=.60 for score,_,_ in choices])
        spare=len(keep)%2
        if spare:
            keep=keep[:-1]
        assert len(keep)>=2,(split,len(keep))
        stats[split]=dict(eligible=len(rgb),used=len(keep),episodes=len(set(meta[keep,0])),ddp_reserved=spare,
                          rejected=len(rgb)-len(keep)-spare,templates=len(set(choices[i][1] for i in keep)))
        print(split,stats[split],flush=True)
        pack[split+"_rgb"]=rgb[keep]
        pack[split+"_meta"]=meta[keep]
        masks=pack[split+"_mask"]=np.stack([choices[i][2] for i in keep])
        pack[split+"_match"]=np.array([choices[i][:2] for i in keep])
        if split=="train":
            chart(O/"weak_chart.png",rgb[keep],masks)
    np.savez_compressed(O/FILE,**pack)
    with (O/"counts.csv").open("w") as f:
        writer=csv.DictWriter(f,["split",*stats["train"]])
        writer.writeheader()
        for key,row in stats.items():
            writer.writerow(dict(split=key,**row))
    report=dict(verify(O/FILE),stats=stats,sample=cfg["sample"],review=hashfile(O/"review.npz"),
                review_count=64,threshold=.60,seconds=time.monotonic()-t0,labels="template pseudo-labels")
    (O/"quality.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
