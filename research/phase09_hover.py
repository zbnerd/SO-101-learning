"""Phase 9c. Independent RGB-guided open-gripper reach diagnostic on Kaggle CPU."""
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.optimize import lsq_linear
import sklearn
from sklearn.neighbors import KNeighborsRegressor

import phase09_pick as pick
from phase09_pick import sim, obj, replay, INPUT, OUT, digest

FPS, HEIGHT, WIDTH = 30, 96, 128
Z = .0145
HOME = np.array([0.,-1.03,1.03,.60,.047,obj.OPEN])
TARGET_Z = Z+.05
K = 12


def center(rgb):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    mask = (r>95) & (r>1.34*g) & (g>1.16*b) & (r-b>65) & (r>1.65*b)
    labels,n = ndimage.label(mask,np.ones((3,3)))
    if not n:
        return 0,None,False
    count = np.bincount(labels.ravel())[1:]
    pixels = labels==1+count.argmax()
    y,x = np.nonzero(pixels)
    arm = (g>80)&(b>80)&(r<.72*g)&(r<.72*b)
    edge = bool(np.any(ndimage.binary_dilation(pixels,iterations=2)&arm))
    return len(x),np.array([x.mean(),y.mean()]),edge or (count>=3).sum()>1


def project(uv,z):
    # Pixel centers, square pixels, optical axis down, image right is world -y.
    scale = 2*(.87-z)*np.tan(np.deg2rad(48)/2)/HEIGHT
    return np.array([.13,0.])-scale*(uv[::-1]-np.array([HEIGHT-1,WIDTH-1])/2)


def detect(top, second_view):
    n, uv, ambiguous = center(top)
    if 7<=n<=22 and not ambiguous:
        xy = project(uv,Z+.014)
        if .145<np.linalg.norm(xy)<.305 and xy[0]>.04:
            return "visible",n,None,uv,xy
    # A front camera is a diagnostic second viewpoint, not a policy input.
    count,_,_ = center(second_view())
    return ("defer" if n or count else "absent"), n,count,None,None


def sample(seed, kind):
    rng = np.random.default_rng(seed)
    yaw = rng.choice([-1.,1.])*rng.uniform(.42,1.14)
    if kind=="behind_arm":
        yaw = rng.uniform(-.018,.018)
    xy = rng.uniform(.175,.255)*np.array([np.cos(yaw),np.sin(yaw)])
    # Park unused objects outside the table and both views, never on the workspace.
    slots = [[-3.,-1.-j] for j in range(4)]
    bin_xy = [-2.,-2.]
    if kind in ("single","behind_arm"):
        slots[1] = xy.tolist()
    if kind in ("bin","other"):
        bin_xy = [.16+rng.uniform(-.035,.035),.20+rng.uniform(-.03,.03)]
    if kind=="other":
        for j,pt in zip((0,2,3),([.13,-.21],[.26,-.15],[.2,-.08])):
            slots[j] = (np.array(pt)+rng.uniform(-.014,.014,2)).tolist()
    return dict(seed=seed,objects_xy=slots,bin_xy=bin_xy,bin_yaw=0.)


def bank(mj,m,qa,pads,tilt):
    # Empty-table calibration only. Sample joints first, label each with observed pad midpoint.
    d = mj.MjData(m)
    rng = np.random.default_rng(9304)
    lift = rng.uniform(-1.48,.57,120000)
    elbow = rng.uniform(-.70,1.65,len(lift))
    flex = np.pi/2-tilt-lift-elbow
    candidates = np.column_stack([rng.uniform(-1.68,1.68,len(lift)),lift,elbow,flex])
    candidates = candidates[(flex>.12)&(flex<1.62)]
    commands, centers = [],[]
    for u in candidates:
        d.qpos[qa] = [*u,.047,obj.OPEN]
        mj.mj_forward(m,d)
        p = d.geom_xpos[pads].mean(0)
        if .018<p[2]<.19 and .12<np.linalg.norm(p[:2])<.32 and p[0]>.01:
            commands.append(u)
            centers.append(p)
    points = np.stack(centers)
    knn = KNeighborsRegressor(n_neighbors=K,weights="distance",algorithm="kd_tree")
    knn.fit(points, np.stack(commands))
    return knn,len(candidates),len(points)


def plan(knn,xy,tcp):
    delta = np.r_[xy,TARGET_Z]-tcp
    final = tcp+delta
    goals = np.stack([final+[0,0,.055],final])
    radii = [model.kneighbors(p[None])[0].max() for model,p in zip(knn,goals)]
    if max(radii)>.035:
        return None,radii
    above, end = [np.r_[model.predict(p[None])[0],.047,obj.OPEN] for model,p in zip(knn,goals)]
    def transition(a,b,n):
        t = np.arange(1,n+1)[:,None]/n
        return a+(b-a)*(t*t*(3-2*t))
    return np.vstack([transition(HOME,above,40),transition(above,end,28),np.tile(end,(22,1))]),radii


def gap_distance(m,d,pads):
    # As in phase09_match.distances. A supporting plane bounds the fit error.
    left,right = d.geom_xmat[pads].reshape(2,3,3)
    matrix = np.c_[left,-right]
    half = m.geom_size[pads].ravel()
    shift = d.geom_xpos[pads[1]]-d.geom_xpos[pads[0]]
    fit = lsq_linear(matrix,shift,bounds=(-half,half),method="bvls",tol=1e-13)
    v = shift-matrix@fit.x
    norm = np.linalg.norm(v)
    lower = (v@shift-abs(v@matrix)@half)/max(norm,1e-12)
    assert fit.success and norm-max(0.,lower)<1e-8
    return norm


def rollout(mj, m, d, qa, ua, pads, actions, target, seed):
    # The actual target enters only scoring, never action generation.
    previous = d.geom_xpos[pads].mean(0)
    rows = []
    block = m.geom("block_shape").id
    touched = False
    for frame,u in enumerate(actions,1):
        d.ctrl[ua] = u
        mj.mj_step(m,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert not np.any(d.warning.number) and np.isfinite(d.qpos).all()
        tcp = d.geom_xpos[pads].mean(0)
        gap = gap_distance(m,d,pads)
        api = mj.mj_geomDistance(m,d,*pads,1.,None)
        for a,b in d.contact.geom:
            if block in (a,b) and (b if a==block else a)!=m.geom("table").id:
                touched = True
        shift = np.linalg.norm(d.body("block").xpos-target)
        rows.append(dict(seed=seed,frame=frame,sim_s=frame/FPS,xy_mm=np.linalg.norm(tcp[:2]-target[:2])*1000,
                         dz_mm=(tcp[2]-target[2]-.05)*1000,gap_mm=1000*gap,api_gap_mm=1000*api,
                         step_mm=1000*np.linalg.norm(tcp-previous),shift_mm=1000*shift,
                         touched=int(touched),x=tcp[0],y=tcp[1],z=tcp[2],
                         **{f"q_{n}":v for n,v in zip(sim.NAMES,d.qpos[qa])},
                         **{f"ctrl_{n}":v for n,v in zip(sim.NAMES,u)}))
        previous = tcp
    tail = rows[-15:]
    in_zone = [x["xy_mm"]<=20 and abs(x["dz_mm"])<=15 for x in rows]
    stopped = all(x["step_mm"]<=1 for x in tail)
    opened = min(x["gap_mm"] for x in rows)>=30
    stable = max(x["shift_mm"] for x in rows)<=2
    ok = all(in_zone[-15:]) and stopped and opened and stable and not touched
    return dict(ever=any(in_zone),dwell=all(in_zone[-15:]),opened=opened,stopped=stopped,
                touched=touched,stable=stable,success=ok,final_xy_mm=tail[-1]["xy_mm"],
                final_dz_mm=tail[-1]["dz_mm"],min_gap_mm=min(x["gap_mm"] for x in rows)),rows


def write(name,rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    start = perf_counter()
    mj,_,*_ = replay.scene(False)
    root = next(INPUT.rglob("scene_check.json")).with_name("sim_assets")
    m = obj.build(mj,root,circular=True)
    qa,ua,lo,hi = sim.indices(mj,m)
    pads = [m.geom(x).id for x in ("left_pad","right_pad")]
    m.vis.quality.offsamples = 1
    m.geom_rgba[np.isin(m.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    tilts = [.44,.16]
    knn,n,count = zip(*(bank(mj,m,qa,pads,tilt) for tilt in tilts))
    report = dict(source=digest(Path(__file__)),scene=replay.SCENE,geometry=digest(Path(obj.__file__)),
                  pick=digest(Path(pick.__file__)),fps=FPS,substeps=obj.SUBSTEPS,mujoco=mj.__version__,
                  numpy=np.__version__,sklearn=sklearn.__version__,k=K,candidates=n,bank=count,tilts=tilts,
                  train_seed=9304,setup_seconds=perf_counter()-start)
    print("Calibration",n,count,flush=True)
    d = mj.MjData(m)
    results,trace = [],[]
    cases = [("single",1000,30),("empty",2000,10),("bin",2100,10),("other",2200,10),("behind_arm",3000,15)]
    cases += [(name,base+5000,n) for name,base,n in cases]
    fig,axes = plt.subplots(2,5,figsize=(12,4.5),layout="constrained")
    with mj.Renderer(m,height=HEIGHT,width=WIDTH) as renderer:
        def render(name):
            renderer.update_scene(d,camera=name,scene_option=opts)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            return renderer.render()
        for i,(kind,base,num) in enumerate(cases):
            for seed in range(base,base+num):
                scene = sample(seed,kind)
                pick.place(mj,m,d,scene,qa,ua)
                for item,loc in zip(obj.ITEMS,scene["objects_xy"]):
                    if loc[0]<-1:
                        d.joint(item+"_free").qpos[2] = -5.
                mj.mj_forward(m,d)
                rgb = render("top")
                label,pixels,aux,uv,xy = detect(rgb,lambda:render("front"))
                tcp = d.geom_xpos[pads].mean(0)
                actions,radii = plan(knn,xy,tcp) if label=="visible" else (None,[None,None])
                if actions is not None:
                    assert np.all(actions>=lo) and np.all(actions<=hi)
                row = dict(seed=seed,case=kind,split="new" if i>=5 else "diagnostic",
                           radius_high=radii[0],radius_end=radii[1],decision=label,pixels=pixels,front_pixels=aux,
                           commanded=actions is not None,success=False)
                # Evaluate visibility after the decision using simulator geometry IDs.
                renderer.enable_segmentation_rendering()
                seg = render("top")
                renderer.disable_segmentation_rendering()
                row["cube_pixels_truth"] = int(((seg[:,:,0]==m.geom("block_shape").id)&
                                               (seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM)).sum())
                target = d.body("block").xpos.copy()
                if kind in ("single","behind_arm"):
                    row.update(true_x=target[0],true_y=target[1])
                    if uv is not None:
                        row.update(pixel_x=uv[0],pixel_y=uv[1],pred_x=xy[0],pred_y=xy[1],
                                   rel_x=xy[0]-tcp[0],rel_y=xy[1]-tcp[1],rel_z=TARGET_Z-tcp[2],
                                   err_mm=1000*np.linalg.norm(xy-target[:2]),
                                   ground_mm=1000*np.linalg.norm(project(uv,0)-target[:2]),
                                   center_mm=1000*np.linalg.norm(project(uv,Z)-target[:2]))
                if seed<base+2 and i>=5:
                    ax = axes[seed-base,i-5]
                    ax.imshow(rgb)
                    if uv is not None:
                        ax.scatter(*uv,facecolors="none",edgecolors="#aa1565",s=75)
                    ax.set_title(f"{kind} {seed}\n{label}",fontsize=9)
                    ax.axis("off")
                if actions is not None:
                    metrics, samples = rollout(mj,m,d,qa,ua,pads,actions,target,seed)
                    row.update(metrics)
                    trace.extend(samples)
                results.append(row)
            print(kind,sum(x["commanded"] for x in results if x["case"]==kind),
                  sum(x["success"] for x in results if x["case"]==kind),flush=True)
    fig.savefig(OUT/"detections.png",dpi=150)
    plt.close(fig)
    write("cases.csv",results)
    write("motion.csv",trace)
    report["seconds"]=perf_counter()-start
    (OUT/"hover.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
