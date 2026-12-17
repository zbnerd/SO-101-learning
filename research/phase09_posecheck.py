"""Independent rotation sweep, geometric scoring only. Never step towards the surface."""
from dataclasses import asdict
import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import phase09_prepose as geo
from phase09_reobserve import Table, detect, policy, paths, trial, h, scene

ORDER = ("block","pen","yellow_tube","can","dark_case","bottle","cup","glasses","pliers",
         "brick","sponge","ball","pipe","clip","tin","pink_bar","soft_bundle")
SHOW = ("block","pen","glasses","cup")
# Evaluation-only local opposing face separations in mm.
WIDTHS = dict(block=28,pen=11,yellow_tube=16,can=24,dark_case=24,brick=22,glasses=18,
              pink_bar=18,tin=36,sponge=40,cup=54)


def error(name,yaw,angle):
    if name not in WIDTHS or name in ("can","cup"):
        return None
    expected = angle if name in ("block","brick","glasses") else angle+np.pi/2
    return np.rad2deg(abs(geo.wrap(yaw-expected,np.pi/2 if name=="block" else np.pi)))


def panel(ax,obs,rgb,candidates,chosen,name):
    it = obs.item
    a,b,c,d = it.bbox
    first,second,third = ax
    first.imshow(rgb)
    first.contour(it.mask.astype(float),levels=[.5],colors=["lime"])
    first.add_patch(plt.Rectangle((a,b),c-a,d-b,color="yellow",fill=False))
    first.set(xlim=(a-12,c+12),ylim=(d+8,b-8),title=f"{name} / {it.class_name} {it.confidence:.2f}")
    first.axis("off")
    p = obs.xyz*1000
    x,y,z = p.T
    second.scatter(x,y,c=z,s=11,cmap="Blues")
    axis=geo.direction(geo.axes(p[:,:2])[0])*np.ptp(p[:,:2],axis=0).max()*.45
    mid=it.position[:2]*1000
    second.plot(*(mid+np.outer([-1,1],axis)).T,"k--",lw=1)
    second.scatter(*mid,marker="+",color="k")
    for v in candidates:
        color = "#00855b" if v is chosen else "#ec971a" if v.reason=="ready" else "#c02746"
        second.plot(*(v.contacts[:,:2]*1000).T,"o-",color=color,lw=2,markersize=3)
    second.set_aspect("equal",adjustable="datalim")
    second.set_title(f"Selected {chosen.width*1000:.1f} mm" if chosen else "HOLD / no accepted pose")
    third.scatter(x,y,z,c=z,s=4)
    if chosen:
        third.plot(*(chosen.contacts*1000).T,"go-")
        third.quiver(*(chosen.pre*1000),*chosen.approach,length=28,color="green")
    third.set(xlabel="X",ylabel="Y",zlabel="Z",zlim=(0,max(90,z.max()+55)))


def main():
    model,t = policy.load(),Table()
    planner = paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags = t.m.opt.enableflags
    rows,records=[],[]
    fig=plt.figure(figsize=(12,14))
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        for split,base,angles in (("validation",1900000,[15,75]),("test",1910000,[0,30,45,60,90])):
            for j,name in enumerate(ORDER):
                for i,deg in enumerate(angles):
                    seed=base+j*100+i
                    angle=np.deg2rad(deg)
                    xy=np.array([.18,.14]) if split=="test" else np.array([.19,-.135])
                    t.configure(seed,False)
                    t.place([scene.prop(name,xy,j%7,angle)])
                    data,refs=t.snapshot(r,base+j,0)
                    start=perf_counter()
                    items,orphan=detect(data,refs,model)
                    row=dict(split=split,name=name,seed=seed,angle_deg=deg,count=len(items),
                             generated=0,valid=0,ik=0,accepted=0,status="no_instance")
                    rows.append(row)
                    if len(items)!=1:
                        continue
                    o=items[0]
                    z,cam=data["top"]
                    obs=geo.instance(o,z,cam,0.,None)
                    candidates=geo.proposals(obs)
                    chosen=None
                    for v in candidates:
                        if v.reason=="ready":
                            row["valid"]+=1
                            if geo.solve_pose(planner,v):
                                row["ik"]+=1
                                if chosen is None and o.status=="visible" and o.confirmed and not orphan:
                                    chosen=v
                        records.append(dict(seed=seed,detected=o.class_name,confidence=o.confidence,
                                            position=o.position,dimensions=o.dimensions,orientation=o.orientation,**asdict(v)))
                    ms=1000*(perf_counter()-start)
                    # All geometric labels below this line are evaluator-only.
                    pca,rect,center=geo.axes(obs.xyz[:,:2])
                    a,b,c,d=o.bbox
                    bbox=cam.plane(np.array([[(a+c-1)/2,(b+d-1)/2]]),o.top[2])[0,:2]
                    gt=t.label(r,name)
                    row.update(detected=o.class_name,confidence=o.confidence,ms=ms,generated=len(candidates),
                        mask_iou=(gt&o.mask).sum()/(gt|o.mask).sum(),
                        pca_deg=error(name,pca+np.pi/2,angle),rect_deg=error(name,rect+np.pi/2,angle),
                        box_mm=np.linalg.norm(bbox-xy)*1000,centroid_mm=np.linalg.norm(obs.xyz[:,:2].mean(0)-xy)*1000,
                        rect_mm=np.linalg.norm(center-xy)*1000,
                        height_error_mm=abs(o.top[2]*1000-scene.cat.SIZES[name][0]),
                        status=o.status if o.status!="visible" else candidates[0].reason if candidates else "empty")
                    if chosen:
                        v=chosen
                        row.update(accepted=1,status="pre_ik",wrist_rad=v.q[4],yaw_deg=np.rad2deg(v.yaw),
                            orientation_error_deg=error(name,v.yaw,angle),point_center_mm=np.linalg.norm(v.grasp[:2]-xy)*1000,
                            opening_mm=v.width*1000,width_error_mm=abs(v.width*1000-6-WIDTHS[name]) if name in WIDTHS else None,
                            approach_z=v.approach[2])
                    if name in SHOW and deg==30:
                        k=SHOW.index(name)*3
                        axs=[fig.add_subplot(4,3,k+l+1,projection="3d" if l==2 else None) for l in range(3)]
                        panel(axs,obs,scene.four.sense(t.mj,t.m,t.d,t.opts,r,"top")[0],candidates,chosen,name)
            print(split,len(rows),flush=True)
    fig.suptitle("Camera mask | PCA & contacts (green selected, amber alternative, red excluded) | Base point cloud [mm]")
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(h.OUT/"contacts.png",dpi=140)
    h.write("rotation.csv",rows)
    (h.OUT/"candidates.json").write_text(json.dumps(records,default=lambda a:np.asarray(a).tolist(),allow_nan=False))


if __name__=="__main__":
    main()
