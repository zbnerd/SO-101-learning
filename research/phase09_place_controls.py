"""Separate stationary sensor tests. No pick, transport or actor commands in these scenes."""
import numpy as np
from phase09_place_task import bins,scan,h,rig,ctl,detached,supported


def examine(t,r,seed,kind,grid):
    setup=bins.layout(seed,kind)
    t.configure(seed,False)
    t.place(setup)
    _,(prior,reason)=bins.observe(t,r,seed,0)
    if prior is None or reason!="clear":
        return [dict(seed=seed,kind=kind,case="prior",reason=reason)]
    out=[]
    for i,case in enumerate(("empty","outside","rest","rotated","raised","on_rim","occupied",
                             "blocked","shifted","rotated_bin","high_floor","far")):
        specs=bins.layout(seed,kind)
        cube,dest=specs
        if case=="shifted":
            dest["xy"]=dest["xy"]+[.032,0.]
        if case=="far":
            dest["xy"]=np.array([.49,-.27])
        if case=="rotated_bin":
            dest["angle"]+=.45
        t.configure(seed,False)
        with_cube=case in ("outside","rest","rotated","raised","on_rim","occupied")
        if with_cube and case!="outside":
            dx=dict(on_rim=.100,occupied=.032).get(case,0.)
            cube.update(xy=dest["xy"]+[dx,0.],angle=.6 if case=="rotated" else 0.)
        t.place(specs if with_cube else specs[1:])
        # Independent static depth fixtures, configured entirely before observation.
        if with_cube and case!="outside":
            t.d.joint("block_free").qpos[2]={"on_rim":.062,"raised":.036}.get(case,.018)
        if case=="high_floor":
            t.m.body(kind).pos[2]=.006
        t.mj.mj_forward(t.m,t.d)
        views=scan.depths(t,r,seed,i+40)
        if case=="blocked":
            views=[a[a[:,0]<prior.center[0]] for a in views]
        info,b=scan.measure(views,prior)
        if case in ("empty","occupied") and seed<2621002:
            xyz=np.vstack(views)
            gx,gy=np.rint((xyz[:,:2]-prior.center)*200).astype(int).T
            sel=(abs(gx)<=24)&(abs(gy)<=24)&(xyz[:,2]<.055)
            z=np.full((49,49),-1.)
            np.maximum.at(z,(gy[sel]+24,gx[sel]+24),1000*xyz[sel,2])
            for j,values in enumerate(z):
                grid.append(dict(seed=seed,kind=kind,case=case,y=(j-24)*5,
                            **{str((k-24)*5):round(x,2) for k,x in enumerate(values)}))
        obs=scan.seated(views,prior,.028)
        out.append(dict(seed=seed,kind=kind,case=case,clear=int(b is not None),
                        visible=int(obs is not None),floor_seen=info.get("seen"),rim=info["rim"],
                        station_positive=int(case in ("rest","rotated","occupied"))))
    return out


def run():
    rows,grid,angles=[],[],[]
    with rig() as (t,r,p,model):
        for seed in range(2621000,2621004):
            rows.extend(examine(t,r,seed,("round_bin","square_bin")[seed%2],grid))
            for yaw in (0,15,30,45):
                specs=bins.layout(seed,("round_bin","square_bin")[seed%2])
                specs[0]["angle"]=np.deg2rad(yaw)
                t.configure(seed,False)
                t.place(specs)
                obs,items,status=bins.cam.servo.initial(t,r,model,seed,"block")
                angles.append(dict(seed=seed,cube_deg=yaw,status=status,
                                   detections=len(items),ready=int(obs is not None)))
        h.write("angles.csv",angles)
        h.write("fixtures.csv",rows)
        h.write("patch.csv",grid)
    decisions=[]
    for case,f,jaw,load in [("nominal",[0,0],.48,.25),("no_support",[0,0],.48,0),
                             ("jam",[2,2],.29,.25),("sticky",[.3,.01],.48,.25),
                             ("overload",[0,0],.48,3.1)]:
        decisions.append(dict(case=case,release=int(supported([load]*4)),
                              retreat=int(detached(f,jaw,[load]*4))))
    for case,f,change in [("slip",[1,1],.021),("drop",[0,0],-.03),("one",[0,1],0)]:
        decisions.append(dict(case=case,alarm=ctl.monitor(f,False,False,change)))
    h.write("switches.csv",decisions)


def regression():
    """Repeat only the 9k prefix and B proposal. No preview physics or transport."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import os
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","LP_NUM_THREADS"):
        os.environ[k]="1"
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:
        batches=list(pool.map(recheck,range(3)))
    h.write("regression.csv",[r for group in batches for r in group])


def recheck(index):
    from time import sleep
    from phase09_place import transfer_plan
    sleep(index*.6)
    rows=[]
    with rig() as (t,r,p,model):
        for seed in range(2551000+index*10,2551010+index*10):
            shape=("round_bin","square_bin")[seed%2]
            row,result=bins.session(t,r,p,model,seed,shape,"E")
            row["plan_planned"]=0
            if result:
                _,_,row["plan_reason"]=transfer_plan(t,p,result,seed,"B",row)
            rows.append(row)
            print("regression",seed,row["status"],row["plan_planned"],flush=True)
    return rows
