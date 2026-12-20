"""9t. Independent Oracle and sensor preflight, no task result from a planning query."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import importlib.util
import json
import sys
import resource
from dataclasses import replace
from phase09_watch import sample
import numpy as np
import torch
import phase09_catalog as cat
from phase09_range_layout import scene
from phase09_gates_probe import h,rig,parallel,cam,bins,policy,ortho
from phase09_gates_ledger import episode,ROOT,space,bench,filehash
from phase09_tamp import Body,Scene,search,Replanner
from phase09_tamp_graph import world,BUFFERS,SUPPORTED
from phase09_fsm_task import arm
from phase09_expert import wire
from hashlib import sha256

LEGACY=(11,23,37,53,71)
PILOT=sys.argv[1]!="holdout"
REFIT=sys.argv[1]!="graph"
LEVELS=["single","neighbor","entry","occlusion","transport","two","regrasp","two_goals","same","random","mixed"]


def fixture(seed,level):
    if seed in LEGACY:
        return scene("3b",seed,Path("pick.json")).props(cam.scene.prop)
    rng=np.random.default_rng(seed)
    x,y=np.array([.177,.15])+rng.uniform(-.005,.005,2)
    if level in (6,10):
        x,y=.091+rng.uniform(-.003,.003),.242+rng.uniform(-.003,.003)
    extra={1:[("can",.28,.2)],2:[("can",x+.048,y)],3:[("cup",x+.061,y-.02)],
        4:[("bottle",.152,.02)],5:[("can",x+.05,y),("brick",x,y-.056)],
        7:[("brick",.098,.188)],8:[("second_block",.10,.19)],9:[("pen",.30,.15),("yellow_tube",.06,.27)],
        10:[("can",x+.052,y)]}
    if level==9:
        x,y=rng.uniform(.137,.202),rng.uniform(.121,.163)
    result=[cam.scene.prop("block",[x,y],0,rng.uniform(-.10,.10)),
            cam.scene.prop(("round_bin","square_bin")[seed%2],np.array([.112,-.229])+rng.uniform(-.005,.005,2),1,0)]
    for k,u,v in extra.get(level,[]):
        result.append(cam.scene.prop(k,np.array([u,v])+rng.uniform(-.002,.002,2),3,0))
    return result


def oracle(props,t,request,rights):
    obj=[]
    for i,spec in enumerate(props):
        name=spec["name"]
        body=t.d.body(name)
        if name in cat.DESTS:
            dest=tuple(body.xpos[:2])
            continue
        k=name.removeprefix("second_")
        ht,r=cat.SIZES[k]
        obj.append(Body("oracle"+str(i),k,tuple(body.xpos[:2]),r/1000,ht/1000,spec["angle"],
                        movable=k in rights,graspable=k in SUPPORTED,goal=k in request))
    return Scene(tuple(obj),dest,BUFFERS)


def sense(t,r,model,s,rights,request,db):
    history=defaultdict(list)
    tracker=policy.Tracker()
    for frame in range(3):
        obs,n,data,refs,ms=sample(t,r,model,s,frame)
        items=tracker.update([o.item for o in obs])
        entries={}
        for k,(z,c) in data.items():
            entries[k]=z
            entries[k+"_ref"]=refs[k]
            entries[k+"_cal"]=np.r_[c.origin,c.rotation.ravel(),c.fovy]
        for o in items:
            history[o.object_id].append(tuple(o.position))
            entries["mask"+str(o.object_id)]=o.mask
        source=db.arrays("sensor",f"depth{frame}",**entries)
        db.event("observation",channel="sensor",frame=frame,source=source,orphan=n,ms=ms,
            objects=[{k:v for k,v in vars(o).items() if k not in ("mask","inside")} for o in items])
    packet=data,refs
    b,why=bins.destination(packet)
    xyz,*_=bins.cloud(packet)
    rgbs={}
    for name in ("top","front","wrist_cam"):
        r.update_scene(t.d,camera=name,scene_option=t.opts)
        rgbs[name]=r.render().copy()
    db.arrays("sensor","rgb0",**rgbs)
    return world(items,history,b,xyz,n,request,rights)


def experiment(args,seed,level):
    t,r,p,model=args
    props=fixture(seed,level)
    split="regression" if seed in LEGACY else "diagnostic" if PILOT else "test"
    rights={"block","can","brick"}
    request=("block","brick") if level==7 else ("block","block") if level==8 else ("block",)
    t.configure(seed,False)
    t.place(props)
    space(ROOT,100_000_000)
    fp=sha256(wire(props)).hexdigest()
    db=episode(sys.argv[1],seed,fp,split,"query")
    db.meta.update(source_graph=filehash(Path(__file__)),planner=filehash(Path("phase09_tamp.py")),
                   perception=filehash(Path("phase09_tamp_graph.py")))
    original=t.d.qpos.copy()
    if sys.argv[1] in ("calibrated","holdout"):
        # Only calibrate the detached kinematic model. It is not the live multi-object table.
        from phase09_feedback import scenes,h as ref
        mj,m,_,_,(qa,ua,*_)=p.empty
        assert p.m is not t.m and p.d is not t.d
        mj.mj_forward(m,p.d)
        before=[(int(c.geom1),int(c.geom2)) for c in p.d.contact]
        scenes.reset(mj,m,p.d,qa,ua,ref.sample(0,"empty"))
        db.event("event",name="empty_model",previous=before,after=p.d.ncon)
        stats_cal=dict(initial_contacts=len(before),calibrated_contacts=p.d.ncon)
    else:
        stats_cal={}
    estimated=sense(t,r,model,seed,rights,request,db)
    stage,actions,stats=[],[],[]
    for kind in ("sensor","oracle"):
        # Only instantiate the reference view after every sensor query has finished.
        observed=estimated if kind=="sensor" else oracle(props,t,request,rights)
        label="plans" if kind=="sensor" else "truth"
        def log(key,parent=None,**kwargs):
            return db.event(key,parent,channel=label,**kwargs)
        log("graph",scene=observed.graph(),source=kind,request=request)
        memo={}
        shared={}
        def try_pose(xy,z,yaw):
            from phase09_gates_axes import fit,passes
            az=np.arctan2(xy[1],xy[0])
            xyz=np.r_[xy,z]
            for tilt in ([.16,.24,.32] if z>.05 else [0.,.08]):
                for wrist in (0.,1.55,-1.55):
                    start=np.r_[-az,-.35,.35,1.25,wrist,.4]
                    tic=perf_counter()
                    q,info=fit(p,start,xyz,yaw,.4,tilt,reverse=True)
                    ok=bool(passes(info) and info["contact_free"])
                    log("ik",goal=xyz,yaw=yaw,tilt=tilt,initial=start,reachable=ok,budget=24,
                        ms=(perf_counter()-tic)*1000,**info)
                    if ok:
                        return True
            return False

        def check(x,end,yaw,via):
            probes=[(x.position,x.height+.05),(x.position,x.height*.5+.004),*([(via,.115)] if via else []),(end,.105),(end,x.height*.5+.009)]
            for step,(xy,z) in enumerate(probes):
                key=(xy,z,round(yaw,5))
                if REFIT:
                    if key not in shared:
                        shared[key]=try_pose(xy,z,yaw)
                    memo[key]=shared[key]
                if key not in memo:
                    start=np.r_[-np.arctan2(xy[1],xy[0]),-.35,.35,1.25,cam.geo.wrap(yaw+np.arctan2(xy[1],xy[0]),2*np.pi),.4]
                    tic=perf_counter()
                    q=arm.solve(p,start,np.r_[xy,z],yaw,.4,.16 if z>.05 else 0.)
                    if q is not None:
                        actual=arm.pose(p,q)[1]
                        if abs(cam.geo.wrap(actual-yaw,2*np.pi))>.008 or p.d.ncon:
                            q=None
                    memo[key]=q is not None
                    log("ik",goal=[*xy,z],yaw=yaw,initial=start,q=q,reachable=q is not None,budget=24,ms=(perf_counter()-tic)*1000)
                if not memo[key]:
                    return ("pre","pinch","via","above","place")[step if via or step<2 else step+1] if REFIT else "pose"
            return ""
        trials=[(alg,"F","cost","B4") for alg in ("P0","P1","P2","P3","P4","P6")]
        trials.extend([("P4",m,"cost","B4") for m in "ABCDE"])
        if PILOT:
            trials.extend([("P4","F",o,"B4") for o in ("specified","nearest","grasp","largest")])
            trials.extend([("P4","F","cost",b) for b in ("B0","B1","B2","B3")])
        for alg,mode,order,buff in trials:
            memo.clear()
            cold=len(shared)
            begin=len(db.records[label])
            res=search(observed,check,log,alg,mode,16,order,buff)
            plan=res.pop("plan")
            row=dict(seed=seed,level=level,scene=fp,split=split,kind=kind,algorithm=alg,mode=mode,order=order,buffer=buff,
                visible=int(observed.verified),buffers=len(observed.buffers),nodes=len(db.records[label])-begin,
                ik=len(memo),cold=len(shared)-cold,plan_found=int(bool(plan)),executed=0,order_found="|".join(a["action"]+"-"+a["key"] for a in plan),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**res,**stats_cal)
            stage.append(row)
            if alg=="P4" and mode=="F" and order=="cost" and buff=="B4":
                for key,entry in enumerate(db.records[label][begin:]):
                    detail=entry["data"]
                    if entry["kind"]=="candidate":
                        edge=detail["edge"]
                        actions.append(dict(seed=seed,kind=kind,node=entry["id"],parent=entry["parent"],status=detail["status"],
                           reason=detail["reason"],action=edge["action"],actor=edge["key"],axis=edge["axis"],cost=edge["cost"],
                           x=edge["to"][0],y=edge["to"][1],depth=detail["depth"]))
        if PILOT:
            for fault in ("obstacle_changed","slip","grasp_fail","one_pad","observation_lost","buffer_occupied",
                          "blocked","destination_shift","lost_id","regrasp_failure"):
                # Inject changes into the forecast only. Leave the live engine untouched.
                alt=replace(observed,revision=1)
                if fault=="observation_lost":
                    alt=replace(alt,verified=False)
                if fault=="buffer_occupied":
                    alt=replace(alt,buffers=())
                if fault=="destination_shift" and alt.bin_xy:
                    alt=replace(alt,bin_xy=(alt.bin_xy[0]+.005,alt.bin_xy[1]))
                if fault in ("obstacle_changed","blocked") and alt.objects:
                    alt=replace(alt,objects=(*alt.objects,Body("foreign","unknown",alt.objects[0].position,.02,.09)))
                controller=Replanner()
                def resolve(view):
                    return search(view,check,log,"P6","F",16)["status"]
                status=controller.handle(alt,fault,resolve)
                repeated=controller.handle(alt,fault,resolve)
                assert repeated=="safe_stop"
                actions.append(dict(seed=seed,kind=kind,status=status,action="replan",reason=fault,repeated=repeated))
                log("replan",fault=fault,revision=1,status=status,repeated=repeated,executed=False)
    assert np.array_equal(original,t.d.qpos) and t.d.time==0
    db.arrays("truth","seg0",ids=ortho(t,r),qpos=original)
    db.event("evaluation",channel="labels",physical=None,termination="preview_only")
    m=db.finish(frames=1,physics=0,mujoco=t.mj.__version__)
    sizes=bench(db.dst)
    stats.append(dict(**sizes,sha=filehash(db.dst/"manifest.json"),steps=0,frames=1))
    print("DONE",seed,flush=True)
    return stage,actions,stats


def worker(i):
    torch.set_num_threads(1)
    data=[[],[],[]]
    count=1 if PILOT else 10
    todo=[((3960000 if PILOT else 3970000)+100*level+n,level) for n in range(count) for level in range(11)]
    if PILOT:
        todo.extend((s,-1) for s in LEGACY)
    with rig() as args:
        for seed,level in todo[i::3]:
            for rows,records in zip(data,experiment(args,seed,level)):
                rows.extend(records)
        if not i:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,levels=LEVELS,
                 pddlstream=importlib.util.find_spec("pddlstream") is not None,dispatch=False,pilot=PILOT)))
    return data


if __name__=="__main__":
    if not PILOT:
        spec=json.loads(Path("planning.json").read_text())
        for path,signature in spec["source"].items():
            assert filehash(Path(path))==signature
    parallel(worker,("queries","edges","sizes"))
    if sys.argv[1]=="calibrated":
        import csv
        receipts=[]
        base,=[d for d in Path("/kaggle/input").rglob("blocks") if "so101-gates-compress" in d.parts and d.is_dir()]
        with Path("compression.csv").open() as f:
            for r in csv.DictReader(f):
                for fn in ("payload.zst","index.json","views.jsonl","frames.parquet"):
                    if r[fn]:
                        path=base/r["id"]/fn
                        stamp=filehash(path)
                        assert stamp==r[fn]
                        receipts.append(dict(id=r["id"],name=fn,bytes=path.stat().st_size,sha256=stamp))
        assert len(receipts)==60
        h.write("checksums.csv",receipts)
