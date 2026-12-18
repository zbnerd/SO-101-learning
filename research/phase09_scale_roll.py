"""9n. Frozen radian policies, command timing and paired low-level vetoes."""
import json
import sys
from time import perf_counter, sleep

import numpy as np
import torch

import phase09_policy as policy
from phase09_compare import Audit, LIMIT, Sensors, arm, bins, h, rig
from phase09_fsm_core import Context, Stop, Supervisor
from phase09_scale_test import FIRST, COUNT, SIZES, KINDS
from phase09_transfer import identity, audit_contacts

GPU_SHA = "956760d4621b59f7581701155e5bca91e0ef39c2db154b35f15b8d5a1d6d31f9"
CHECK_SEED = 2920000


def read(key):
    card, = policy.INPUT.rglob("scale_gpu.json")
    assert policy.digest(card) == GPU_SHA
    report = json.loads(card.read_text())
    kind, count = key.split("_")
    split = report["splits"][count]
    rec = report["runs"][key]
    assert not set(range(FIRST, FIRST+COUNT)).intersection(split["train"]+split["validation"])
    weights = card.with_name(rec["checkpoint"])
    assert policy.digest(weights) == rec["sha256"]
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    assert ck["kind"] == kind and ck["units"] == "rad" and ck["episodes"] == int(count)
    assert ck["split_sha256"] == split["split_sha256"] and ck["epoch"] == rec["epoch"]
    assert ck["config"] == policy.models.CONFIG["video"][kind][0]
    net = policy.models.make("video",kind)
    net.load_state_dict(ck["state_dict"],strict=True)
    stats = ck["stats"]
    assert all(torch.isfinite(v).all() for v in stats.values())
    assert all(torch.all(stats[k]>0) for k in ("action_sd","sd","rgb_sd","diff_sd"))
    return kind, {kind:(net.eval(),stats,rec)}, split


def validate(key):
    """Recorded validation observations. Test no state or image from the held-out scenes."""
    from phase09_scale import episode
    kind, weights, split = read(key)
    path, = policy.INPUT.rglob(f"episode_{CHECK_SEED}.npz")
    assert CHECK_SEED in split["validation"] and policy.digest(path)==split["files"][path.name]
    with np.load(path,allow_pickle=False) as f:
        q, rgb, action = f["q"], f["rgb"], f["action"]
    net,s,rec = weights[kind]
    x = torch.as_tensor(episode(q),dtype=torch.float32)
    noise = torch.randn(len(q),8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    data = dict(x=(x-s["mean"])/s["sd"],rgb=torch.from_numpy(rgb),stats=s,noise=noise)
    indices = np.unique(np.r_[0,1,7,8,np.linspace(0,len(q)-1,21,dtype=int)])
    batch = policy.models.predict(net,kind,data,torch.from_numpy(indices),s).numpy()+q[indices]
    direct = []
    for i in indices:
        history = q[np.maximum(i-np.arange(9),0)].astype(np.float32)
        direct.append(policy.predict(kind,weights,history,rgb[i],noise[i:i+1],0.))
    error = abs(batch-np.asarray(direct)).max()
    assert error < 1.e-5
    return dict(key=key,epoch=rec["epoch"],seed=CHECK_SEED,points=len(indices),
                max_difference_rad=error,sha256=rec["sha256"],
                sample_rmse_rad=np.sqrt(np.mean((batch-action[indices])**2)))


def servo(start,target,j,linear):
    return start+(target-start)*((j+1)/20) if linear else target


def rollout(t,renderer,seed,key,kind,weights,linear,limit,guard_only=False,*,probe=None):
    """Raw plant + simultaneous veto. Freeze guarded score at first veto, never resume it."""
    shape = ("round_bin","square_bin")[seed%2]
    t.configure(seed,False)
    layout = bins.layout(seed,shape)
    t.place(layout if probe is None else probe.layout(layout))
    m,d = t.m,t.d
    audit = Audit(t,shape)
    c = Context(f"{key}/{seed}",state="APPROACH",target="one",destination="one")
    ss = Supervisor(t.lo,t.hi)
    sensors = Sensors(t)
    noise = torch.randn(limit,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    history = np.zeros((9,6),np.float32)
    rows, trace, times = [], [], []
    peak = 0.
    steps = clipped = hits = 0
    active = True
    info = dict(seed=seed,shape=shape,key=key,policy=kind,count=int(key.split("_")[1]),
                control="linear" if linear else "hold")
    tic = perf_counter()

    def finish(mode,reason):
        rows.append(dict(**info,mode=mode,stop=reason,steps=steps,sim_s=d.time,
                         attempts=k+1,clipped=clipped,peak_n=peak,pad_frames=hits,
                         terminal_pairs=audit_contacts(t),**audit.result(reason=="horizon")))

    for k in range(limit):
        start = perf_counter()
        q = d.qpos[t.qa].copy()
        prev = d.ctrl[t.ua].copy()
        history[1:] = history[:-1].copy()
        history[0] = q
        if not k:
            history[:] = q
        rgb = policy.observe(t.mj,renderer,t.opts,d)
        before = perf_counter()
        interpolate = linear
        if probe is None:
            u = policy.predict(kind,weights,history,rgb,noise[k:k+1],0.).astype(float)
        else:
            u,interpolate = probe.command(k,weights,history,rgb,noise[k:k+1])
        end = perf_counter()
        if not k:
            info.update(first_rgb=identity(rgb), first_target=identity(u))
        target = np.clip(u,t.lo,t.hi)
        clipped += int(np.any(target!=u))
        try:
            if not np.isfinite(u).all():
                raise Stop("nonfinite")
            if active:
                c.invalidate()
                c.robot = q,d.qvel[t.va].copy(),prev
                c.stamp,c.observation = d.time,{"frame":k}
                try:
                    ss.check(c,start,perf_counter())
                    ss.approve(c,[u],interpolate,d.time,c.robot)
                except Stop as exc:
                    finish("guard",str(exc))
                    active = False
            if guard_only and not active:
                break
            for j in range(20):
                cmd = servo(prev,target,j,interpolate)
                if active:
                    ss.check(c,start,perf_counter())
                    ss.before(c,d.qpos[t.qa],d.qvel[t.va],cmd,d.time)
                d.ctrl[t.ua] = cmd
                t.mj.mj_step(m,d)
                steps += 1
                if active:
                    try:
                        ss.after(d.qpos[t.qa],d.qvel[t.va],d.time,m.opt.timestep)
                    except Stop as exc:
                        finish("guard",str(exc))
                        active = False
                        if guard_only:
                            raise
                f,alarm,load = sensors.read(t)
                peak = max(peak,max(f))
                if alarm or d.warning.number.any() or not np.isfinite([*f,load]).all():
                    raise Stop("collision_alarm" if alarm else "sensor_invalid")
                if max(f)>arm.FORCE_MAX or load>3:
                    raise Stop("overload")
            audit.sample()
            t.mj.mj_forward(m,d)
            hits += int(max(f)>0)
            if probe is not None or k<10 or k%15==14 or audit.rows[-1]["both"]:
                last = audit.rows[-1]
                trace.append(dict(seed=seed,key=key,control=info["control"],frame=k,
                                  delta_deg=np.degrees(np.sqrt(np.mean((u[:5]-q[:5])**2))),
                                  gap_rad=q[5],left_n=f[0],right_n=f[1],
                                  distance_mm=last["distance_mm"],rise_mm=last["rise_mm"]))
                if probe is not None:
                    # Synchronized post-step measurements for analysis only.
                    xyz = t.tcp()
                    trace[-1].update(after_s=d.time,after_gap_rad=d.qpos[t.qa[5]],
                                     after_distance_mm=1000*np.linalg.norm(xyz-d.body("block").xpos),
                                     tcp_x_mm=1000*xyz[0],tcp_y_mm=1000*xyz[1],tcp_z_mm=1000*xyz[2])
        except Stop as exc:
            if active:
                finish("guard",str(exc))
            if not guard_only:
                finish("raw",str(exc))
            break
        finally:
            times.append([1000*(before-start),1000*(end-before),1000*(perf_counter()-start)])
    else:
        if active:
            finish("guard","horizon")
        if not guard_only:
            finish("raw","horizon")
    elapsed = perf_counter()-tic
    if not guard_only:
        assert len(rows)==2 and rows[0]["steps"]<=rows[1]["steps"]
        # Shared execution times are recorded once. They include veto monitoring until first denial.
        raw = rows[1]
        lat = np.asarray(times)
        raw.update(wall_s=elapsed,late=int((lat[:,2]>1000/30).sum()))
        for i,name in enumerate(("image","inference","loop")):
            raw[name+"_ms"],raw[name+"_p95_ms"] = np.percentile(lat[:,i],[50,95])
    return rows,trace


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.7*index)
    key = sys.argv[1]
    rows, frames = [], []
    with rig() as inputs:
        t = inputs[0]
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            if key=="check":
                for count in SIZES:
                    label = f"{KINDS[index]}_{count}"
                    check = validate(label)
                    kind, weights, _ = read(label)
                    for linear in (False,True):
                        args = t,renderer,CHECK_SEED,label,kind,weights,linear,20
                        pair, _ = rollout(*args)
                        single, _ = rollout(*args,guard_only=True)
                        assert pair[0]==single[0]
                        rows.append(dict(**check,control=pair[0]["control"],
                                         applied=pair[0]["steps"],same=True))
                return rows,frames
            kind, weights, _ = read(key)
            for seed in range(FIRST+index,FIRST+COUNT,3):
                for linear in (False,True):
                    trial, trace = rollout(t,renderer,seed,key,kind,weights,linear,LIMIT)
                    rows.extend(trial)
                    frames.extend(trace)
                    print(seed,key,linear,trial[1]["frames"],trial[1]["stop"],flush=True)
    return rows,frames
