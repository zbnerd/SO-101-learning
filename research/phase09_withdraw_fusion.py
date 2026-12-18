"""Separate sensor challenge and online verdict. No simulated labels in fusion()."""
import numpy as np
from phase09_place_task import arm,scan,bins,rig,h
from phase09_place_surface import surface


def fusion(before,after,visible,opening,forces):
    """Nominal single cube. Reject non-zero preloads, missing data and temporal disagreement."""
    if len(before)<10 or len(after)<30 or not np.all(np.isfinite([*before,*after,opening,*forces])):
        return dict(load_only=0,hybrid=0,stable=0)
    zero=np.median(before)
    x=np.asarray(after)-zero
    level=float(np.median(x))
    load=abs(zero)<.06 and .17<level<.34
    agree=load and visible and opening>=.47 and min(forces)>=0 and max(forces)<arm.TOUCH
    stable=np.ptp(x)<.08 and abs(x[:10].mean()-x[-10:].mean())<.03
    return dict(load_only=int(load),hybrid=int(agree),stable=int(agree and stable),
                preload=zero,delta=level,spread=np.ptp(x))


def wrist(t,r,seed):
    j=t.m.camera("wrist_cam").id
    r.enable_depth_rendering()
    try:
        r.update_scene(t.d,camera="wrist_cam",scene_option=t.opts)
        depth=r.render()
    finally:
        r.disable_depth_rendering()
    c=scan.Camera(t.d.cam_xpos[j],t.d.cam_xmat[j].reshape(3,3),float(t.m.cam_fovy[j]),depth.shape)
    y,x=np.indices(depth.shape)
    rays=c.rays(np.c_[x.ravel(),y.ravel()])
    z=depth.ravel()+np.random.default_rng(seed).normal(0,.00015,depth.size)
    points=c.origin+rays*z[:,None]
    return points[(points[:,2]>0)&(points[:,2]<.16)]


CASES=("rest","rotated","gap_0.5","gap_1.5","gap_3","gap_18","stuck","rim","outside",
       "preload","occluded","drift","missing_load","false_load","noisy_rest","transient")


REFERENCE_MM=27.93  # Median camera return on Validation 2701000..07, rounded to 0.01 mm.


def height_veto(verified,height_mm):
    # Independently calibrated top return relative to the floor in this single-size task.
    # A positive below tolerance remains conditional on the validity of the load cell.
    return int(verified and np.isfinite(height_mm) and abs(height_mm-REFERENCE_MM)<=.25)


def challenge(start=2711000,output="sensors"):

    rows=[]
    with rig() as (t,r,p,model):
        for seed in range(start,start+8):
            kind=("round_bin","square_bin")[seed%2]
            t.configure(seed,False)
            t.place(bins.layout(seed,kind))
            _,(b,why)=bins.observe(t,r,seed,0)
            if b is None or why!="clear":
                raise ValueError(why)
            for i,key in enumerate(CASES):
                # Static camera fixtures only. No motion or actuator control.
                t.configure(seed,False)
                cube,dest=bins.layout(seed,kind)
                if key!="outside":
                    cube.update(xy=dest["xy"]+np.array([.100 if key=="rim" else 0.,0.]),
                                angle=.6 if key=="rotated" else 0.)
                t.place([cube,dest])
                gap=float(key.split("_")[-1]) if key.startswith("gap") else 0.
                if key!="outside":
                    t.d.joint("block_free").qpos[2]=.018+dict(stuck=.001,rim=.044,
                        false_load=.0005,transient=.0015).get(key,gap/1000)
                t.mj.mj_forward(t.m,t.d)
                views=scan.depths(t,r,seed,i+80)
                w=wrist(t,r,seed)
                if key=="occluded":
                    views=[x[x[:,0]<b.center[0]] for x in views]
                    w=w[w[:,0]<b.center[0]]
                pair=[views[0],w]
                xyz=scan.seated(views,b,.028)
                a=xyz is not None
                _,fresh=scan.measure(views,b,True)
                top_mm=1000*(xyz[2]+.014-fresh.floor) if a else np.nan
                extra=surface(views,b,.028)[0] is not None
                limited=surface(pair,b,.028)[0] is not None
                # Recorded nominal level used to inject independent sensor streams.
                # A false constant load under a tiny gap is deliberately indistinguishable.
                rng=np.random.default_rng([seed,i])
                zero=rng.uniform(-.02,.02)
                before=zero+rng.normal(0,.004,30)+.255*(key=="preload")
                level=.255*(key in ("rest","rotated","preload","occluded","drift",
                                     "noisy_rest","false_load","transient"))
                after=zero+level+rng.normal(0,.023 if key=="noisy_rest" else .004,60)
                if key=="drift":
                    after+=np.linspace(-.08,.08,60)
                if key=="transient":
                    after[:10]-=.20
                stuck=key=="stuck"
                obs=fusion(before,after,extra,.29 if stuck else .48,[2.,2.] if stuck else [0.,0.])
                rows.append(dict(seed=seed,case=key,kind=kind,truth=int(key in
                    ("rest","rotated","noisy_rest","missing_load","occluded","drift")),
                    pair=int(limited),slice=int(a),surface=int(extra),top_mm=top_mm,
                    vetted=height_veto(obs["stable"],top_mm),
                    top=int(surface(views[:1],b,.028)[0] is not None),**obs))
    h.write(output+".csv",rows)
