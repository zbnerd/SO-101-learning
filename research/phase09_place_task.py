"""9l continuous task. A refusal ends the trial without any release or return action."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from phase09_place import bins,fb,arm,ctl,scan,transfer_plan,rig,h
from phase09_place_audit import Tape,Sensors,Judge
import phase09_place_motion as motion


def supported(samples):
    return len(samples)>=4 and all(.08<x<3 for x in samples[-4:])


def detached(f,jaw,loads):
    return max(f)<arm.TOUCH and jaw>=motion.OPEN-.01 and supported(loads)


def execute(t,r,p,res,rec,judge,study=None,manager=None):
    seed=rec["seed"]
    planner=getattr(study,"planner",None)
    def plan(method):
        return transfer_plan(t,p,res,seed,method,rec,**({"planner":planner} if planner else {}))
    pl,u,status=manager.transport(plan) if manager else plan(rec["method"])
    if u is None:
        return "plan_"+status
    sensors=Sensors(t)
    jaw=t.d.qpos[t.qa[5]]
    loads=[]
    f=np.zeros(2)

    def follow(stage,path):
        nonlocal f
        tic=perf_counter()
        if manager:
            manager.follow(stage,path)
        t.mj.stage=stage
        contact=None
        for i,cmd in enumerate(path):
            if contact is not None:
                if i>contact+8:
                    break
                cmd=t.d.ctrl[t.ua].copy()
                if manager:
                    manager.support_hold(cmd)
            prev=t.d.ctrl[t.ua].copy()
            for j in range(20):
                t.d.ctrl[t.ua]=prev+(cmd-prev)*(j+1)/20
                t.mj.mj_step(t.m,t.d)
                f,alarm,load=sensors.read(t)
                judge.sample(t,stage,f,load,j==19)
                bad=t.d.warning.number.any() or not np.isfinite([*f,load]).all()
                if bad or alarm or load>3 or max(f)>arm.FORCE_MAX:
                    return stage+"_alarm"
                if stage in ("transfer","lower"):
                    stop=ctl.monitor(f,alarm,bad,t.d.qpos[t.qa[5]]-jaw)
                    if stop:
                        return stage+"_"+stop
                    if stage=="transfer" and load>.02:
                        return "premature_support"
                elif stage in ("withdraw","settle") and max(f)>=arm.TOUCH:
                    return "sticky"
            if stage=="lower" and contact is None and load>(.20 if rec.get("trim",0) else .08):
                contact=i
            loads.append(load)
            t.mj.mj_forward(t.m,t.d)
        rec[stage+"_s"]=rec.get(stage+"_s",0)+perf_counter()-tic
        return ""

    stop=follow("transfer",u)
    if stop:
        return stop
    state=fb.Robot.read(t)
    rec["arrival_mm"]=1000*np.linalg.norm(t.tcp()-[rec["goal_x"],rec["goal_y"],rec["goal_z"]])
    if rec["arrival_mm"]>5 or max(abs(state.velocity))>.02:
        return "arrival"
    rec["transfer"]=1
    tic=perf_counter()
    def inspect(index):
        return scan.measure(scan.depths(t,r,seed,index),pl.bin)
    info,b=manager.inspect(inspect) if manager else inspect(2)
    rec.update({"arr_"+k:x for k,x in info.items()})
    rec["scan_s"]=perf_counter()-tic
    if b is None:
        return "no_free_patch"
    rec["fresh"]=1
    height=b.floor+.0183 if rec["floor_mode"]=="depth" else .023
    path=motion.descent(p,state,np.r_[b.center,height])
    why,rec["lower_clear"]=motion.check(pl,b,state,path,"lower")
    if why!="clear":
        return "lower_"+why
    stop=follow("lower",path)
    rec["initial_load"]=loads[-1]
    rec["trim"]=0
    for i in range(2):
        if stop or supported(loads) or rec["floor_mode"]=="fixed":
            break
        state=fb.Robot.read(t)
        end=state.tcp-[0.,0.,.00015]
        if end[2]<b.floor+.0178:
            break
        step=motion.descent(p,state,end,12)
        why,_=motion.check(pl,b,state,step,"lower")
        if why!="clear":
            return "trim_"+why
        rec["trim"]+=1
        stop=follow("lower",step)
    rec.update(load=loads[-1],low_z=t.tcp()[2])
    if manager and not stop:
        manager.support(loads)
    if stop or not supported(loads):
        return stop or "no_support"
    rec["lower"]=1
    state=fb.Robot.read(t)
    path=motion.opening(p,state,rec["release"])
    why,rec["open_clear"]=motion.check(pl,b,state,path,"open")
    if why!="clear":
        return "open_"+why
    back=motion.retract(p,path[-1].copy())
    why,rec["exit_clear"]=motion.check(pl,b,SimpleNamespace(ctrl=path[-1]),back,"withdraw")
    if why!="clear":
        return "exit_"+why
    stop=follow("open",path)
    if stop or not detached(f,t.d.qpos[t.qa[5]],loads):
        return stop or "uncertain_release"
    rec["opened"]=1
    if study is not None:
        back,why=study.exit(t,r,pl,b,back,rec)
        if back is None:
            return "withdraw_"+why
    why,_=motion.check(pl,b,fb.Robot.read(t),back,"withdraw")
    if why!="clear":
        return "exit_recheck_"+why
    stop=follow("withdraw",back)
    if stop or not detached(f,t.d.qpos[t.qa[5]],loads) or t.tcp()[2]<b.height+.035:
        return stop or "exit_unconfirmed"
    rec["withdraw"]=1
    if manager:
        manager.placement(b)
    shots=[]
    for i in range(3):
        if i:
            stop=follow("settle",np.tile(back[-1],(30,1)))
            if stop:
                return stop
        tic=perf_counter()
        obs=scan.seated(scan.depths(t,r,seed,3+i),b,2*pl.half[0])
        rec["vision_s"]=rec.get("vision_s",0)+perf_counter()-tic
        if obs is not None:
            shots.append(obs)
    rec["shots"]=len(shots)
    if len(shots)==3 and np.linalg.norm(np.ptp(shots,axis=0))<.0015:
        rec.update(vision=1,vision_x=obs[0],vision_y=obs[1],vision_z=obs[2])
    return "confirmed" if rec["vision"] else "uncertain_view"


def trial(t,r,p,model,seed,method="B",release="B",floor_mode="depth",recorder=Tape,study=None):
    tic=perf_counter()
    shape=("round_bin","square_bin")[seed%2]
    api=t.mj
    tape=t.mj=recorder(t)
    try:
        row,result=bins.session(t,r,p,model,seed,shape,"E",getattr(study,"review",None))
        tape.prefix(row)
        rec=dict(**row,method=method,release=release,floor_mode=floor_mode,
                 prefix_s=perf_counter()-tic,plan_planned=0,transfer=0,fresh=0,lower=0,opened=0,
                 withdraw=0,vision=0,seated=0,physical=0,strict=0,unexpected=0,lost=0)
        rec["lift_drop"]=row.get("drop",0)
        rec["end"]=row.get("abort") or row.get("post_reason") or row["status"]
        if result:
            judge=Judge(t,shape)
            rec["end"]=execute(t,r,p,result,rec,judge,study)
            judge.score(t,rec)
        rec.update(pad_recontact=int(rec["end"]=="sticky"),
                   transport_drop=int(rec.get("drop",0) and result is not None))
        rec.update(duration=t.d.time,elapsed=perf_counter()-tic,nframes=len(tape.frames))
        print(seed,method,release,floor_mode,rec["end"],rec["physical"],rec.get("load"),flush=True)
        return rec,tape
    finally:
        t.mj=api


def probe():
    rows=[]
    with rig() as inputs:
        for seed in [2601000,2601003]:
            rec,tape=trial(*inputs,seed)
            rows.append(rec)
            h.write("probe.csv",rows)
            h.write(str(seed)+".csv",tape.frames)


def batch(spec):
    from time import sleep
    index,cases=spec
    sleep(index*.6)
    rows=[]
    trace=[]
    with rig() as inputs:
        for seed,method,release,floor,detail in cases:
            rec,tape=trial(*inputs,seed,method,release,floor)
            rows.append(rec)
            if detail:
                trace.extend(dict(seed=seed,method=method,release=release,floor_mode=floor,**f)
                             for f in tape.frames)
        return rows,trace,inputs[0].mj.__version__,inputs[0].m.opt.timestep


def compare(split):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import json
    import os
    if split=="validate":
        cases=[(s,m,a,z,s==2601000) for s in (2601000,2601003,2601004,2601005)
               for m,a,z in (("B","A","depth"),("B","B","depth"),("B","C","depth"),
                             ("B","B","fixed"),("D","B","depth"))]
    elif split=="test":
        cases=[(s,"B","B","depth",s in (2611000,2611001)) for s in range(2611000,2611030)]
    else:
        raise ValueError(split)
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","LP_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:
        batches=list(pool.map(batch,[(i,cases[i::3]) for i in range(3)]))
    h.write(split+".csv",sorted([r for b in batches for r in b[0]],key=lambda r:r["seed"]))
    trace=[r for b in batches for r in b[1]]
    if trace:
        h.write(split+"_trace.csv",trace)
    (h.OUT/(split+".json")).write_text(json.dumps(dict(split=split,cases=cases,
        dt=batches[0][3],mujoco=batches[0][2],workers=3,substeps=20),indent=2))
