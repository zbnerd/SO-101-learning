"""Counterfactual visibility scoring only. Never use the arm-free labels for planning."""
import numpy as np
import cv2
import matplotlib.pyplot as plt

from phase09_reobserve import h, scene, detect


def run(t,r,model):
    rows=[]
    fig,axes=plt.subplots(2,5,figsize=(15,6))
    arm=t.m.body_rootid[t.m.geom_bodyid]==t.m.body("base").id
    for i,angle in enumerate((0,30,45,60,90)):
        t.configure(1910700+i,False)
        t.place([scene.prop("glasses",[.18,.14],0,np.deg2rad(angle))])
        data,refs=t.snapshot(r,1910007,0)
        items,_=detect(data,refs,model)
        item,=items
        cam=data["top"][1]
        yy,xx=np.indices(cam.shape)
        points=cam.origin+cam.rays(np.c_[xx.ravel(),yy.ravel()])*refs["top"].reshape(-1,1)
        high=points[:,2].reshape(cam.shape)>.05
        mask=item.mask.astype(np.uint8)
        ring=cv2.dilate(mask,np.ones((5,5),np.uint8))>0
        visible=t.label(r,"glasses")
        image=scene.four.sense(t.mj,t.m,t.d,t.opts,r,"top")[0]
        groups=t.m.geom_group.copy()
        original=t.opts.geomgroup.copy()
        try:
            t.m.geom_group[arm]=5
            t.opts.geomgroup[5]=0
            full=t.label(r,"glasses")
            background=t.references(r,t.d.qpos[t.qa])["top"]
        finally:
            t.m.geom_group[:]=groups
            t.opts.geomgroup[:]=original
        lost=full&~visible
        flagged=high&ring
        changed=refs["top"]<background-.002
        rows.append(dict(seed=1910700+i,deg=angle,label=item.class_name,status=item.status,
                         confirmed=int(item.confirmed),visible_px=int(visible.sum()),full_px=int(full.sum()),
                         hidden_px=int(lost.sum()),raised_px=int(flagged.sum()),arm_px=int((flagged&changed).sum()),
                         inside_px=int((high&item.mask).sum()),mask_px=int(mask.sum())))
        a,b,c,d=item.bbox
        for k,ax in enumerate(axes[:,i]):
            ax.imshow(image)
            ax.set(xlim=(a-12,c+12),ylim=(d+11,b-11))
            ax.axis("off")
            if k==0:
                ax.set_title(f"{angle} deg / {item.status}")
            else:
                ax.contour(ring,levels=[.5],colors=["#00ebff"])
                ax.contour(visible,levels=[.5],colors=["#62ff52"])
                for mark,color in ((flagged,"#ff9429"),(lost,"red")):
                    y,x=np.nonzero(mark)
                    ax.scatter(x,y,c=color,marker="s",s=18)
                ax.set_title(f"Raised {flagged.sum()} / hidden {lost.sum()} px")
    fig.suptitle("Glasses | green: visible outline    cyan: safety band    orange: raised reference    red: hidden")
    fig.tight_layout()
    fig.savefig(h.OUT/"glasses.png",dpi=140)
    h.write("glasses.csv",rows)
