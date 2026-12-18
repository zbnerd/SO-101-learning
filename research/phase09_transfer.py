"""9n. Frozen zero-shot policies with and without common low-level command vetoes."""
import json
import sys
from time import perf_counter, sleep
import hashlib
import numpy as np
import torch
import phase09_policy as policy
from phase09_compare import Audit, KINDS, SPLITS, LIMIT, rig, bins, h, arm, Sensors
from phase09_fsm_core import Supervisor, Context, Stop


def identity(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def audit_contacts(t):
    """Terminal diagnostics only, after the sensor has already terminated the trial."""
    from phase09_carry_check import category,labels
    names=labels(t)
    return "+".join(sorted({category(names[a],names[b]) for a,b in t.d.contact.geom}
                           - {"","payload_table"}))


def rollout(t,renderer,cal,seed,kind,weights,guarded):
    shape=("round_bin","square_bin")[seed%2]
    t.configure(seed,False)
    t.place(bins.layout(seed,shape))
    audit=Audit(t,shape)
    d,m=t.d,t.m
    ss=Supervisor(t.lo,t.hi)
    sensors=Sensors(t)
    # The common supervisor needs a movement permission. No teacher FSM stage goes to the model.
    c=Context(f"{kind}/{seed}",state="APPROACH",target="one",destination="one")
    history=np.zeros((9,6),np.float32)
    noise=torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    times=[]
    onset=[]
    reason="horizon"
    clipped=applied=0
    first_clip=-1
    peak=0.
    tic=perf_counter()
    for k in range(LIMIT):
        start=perf_counter()
        history[1:]=history[:-1].copy()
        q=d.qpos[t.qa].copy()
        history[0]=policy.replay.from_angles(cal,q)
        if not k:
            history[1:]=history[0]
        rgb=policy.observe(t.mj,renderer,t.opts,d)
        if k==0:
            assert rgb.shape==(2,96,128,3) and rgb.std(axis=(1,2,3)).min()>1
            first_rgb=identity(rgb)
        before=perf_counter()
        desired=policy.predict(kind,weights,history,rgb,noise[k:k+1],0.)
        end=perf_counter()
        u=policy.replay.to_angles(cal,[desired])[0]
        if not k:
            first_target=identity(u)
        cmd=np.clip(u,t.lo,t.hi)
        clip=bool(np.any(u!=cmd))
        if clip:
            clipped+=1
            if first_clip<0:
                first_clip=k
        mode="guard" if guarded else "raw"
        if k<24:
            onset.append(dict(seed=seed,policy=kind,mode=mode,frame=k,
                         rgb=identity(rgb),target=identity(u),clipped=int(clip),
                         delta_deg=np.rad2deg(np.linalg.norm((u-q)[:5])/np.sqrt(5)),
                         over_rad=max(abs(u-cmd))))
        try:
            if not np.isfinite(u).all():
                raise Stop("nonfinite")
            if guarded:
                c.invalidate()
                c.stamp=d.time
                c.robot=q,d.qvel[t.va].copy(),d.ctrl[t.ua].copy()
                c.observation={"frame":k}
                ss.check(c,start,perf_counter())
                ss.approve(c,[u],False,d.time,c.robot)
            for j in range(20):
                if guarded:
                    ss.check(c,start,perf_counter())
                    ss.before(c,d.qpos[t.qa],d.qvel[t.va],cmd,d.time)
                d.ctrl[t.ua]=cmd
                t.mj.mj_step(m,d)
                applied+=1
                if guarded:
                    ss.after(d.qpos[t.qa],d.qvel[t.va],d.time,m.opt.timestep)
                f,alarm,load=sensors.read(t)
                peak=max(peak,max(f))
                if alarm or d.warning.number.any() or not np.isfinite([*f,load]).all():
                    raise Stop("collision_alarm" if alarm else "sensor_invalid")
                if max(f)>arm.FORCE_MAX or load>3:
                    raise Stop("overload")
            audit.sample()
            t.mj.mj_forward(m,d)
        except Stop as ex:
            reason=str(ex)
            break
        finally:
            times.append([1000*(end-before),1000*(before-start),1000*(perf_counter()-start)])
    lat=np.array(times)
    result=dict(seed=seed,shape=shape,policy=kind,mode=mode,**audit.result(reason=="horizon"),
                attempts=len(times),commands=applied,stop=reason,sim_s=d.time,elapsed=perf_counter()-tic,
                first_clip=first_clip,clipped=clipped,first_rgb=first_rgb,first_target=first_target,
                peak_n=peak,partial=applied%20,terminal_pairs=audit_contacts(t))
    for i,key in enumerate(("inference","observe","loop")):
        result[key+"_ms"],result[key+"_p95_ms"]=np.percentile(lat[:,i],[50,95])
    result["late"]=int((lat[:,2]>1000/30).sum())
    return result,onset


@torch.inference_mode()
def worker(index):
    phase=sys.argv[2]
    first,n=SPLITS[phase]
    sleep(.8*index)
    torch.set_num_threads(1)
    path,=policy.INPUT.rglob("policy.json")
    assert policy.digest(path)==policy.POLICY
    card=json.loads(path.read_text())
    weights={k:policy.load(k,card) for k in KINDS}
    scores,trace=[],[]
    with rig() as inputs:
        import lerobot_calibration as cal
        t=inputs[0]
        if index==0:
            info=dict(weights={k:v[2] for k,v in weights.items()},noise=policy.models.NOISE,
                      torch=str(torch.__version__),numpy=np.__version__,mujoco=t.mj.__version__,
                      source=policy.models.sources(),frames=LIMIT,timestep=t.m.opt.timestep)
            (h.OUT/f"frozen_{phase}.json").write_text(json.dumps(info,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            for seed in range(first+index,first+n,3):
                for kind in KINDS:
                    for guarded in (False,True):
                        row,steps=rollout(t,renderer,cal,seed,kind,weights,guarded)
                        scores.append(row)
                        trace.extend(steps)
                        print(seed,kind,row["mode"],row["frames"],row["stop"],flush=True)
    return scores,trace
