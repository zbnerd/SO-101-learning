"""Kaggle CPU. Independent seeded goals and objects, IK and contact-driven MuJoCo replay."""
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

import phase09_objects as obj
from phase09_objects import ITEMS, WIDTH, HALF, BINSIZE, OPEN, SUBSTEPS
import phase09_trajectory as replay
from phase09_trajectory import sim, INPUT, OUT, digest

SEEDS = (11,23,37,53,71)
LIFT = .115
SLOTS = ((-.049,0),(.044,.042),(.046,-.045),(.047,0))


def rotation(a):
    c,s = np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])


def ik(mj,m,d,xy,z,k,tilt):
    qa,ua,lo,hi = sim.indices(mj,m)
    # Center the object between the fixed and moving pads at the desired pinch width.
    offset = np.array([WIDTH[k]/2-.005,0,obj.TCP_Z])
    target = np.r_[xy,z]
    yaw = np.arctan2(xy[1],xy[0])
    def residual(q):
        d.qpos[qa] = [*q,.047,OPEN]
        mj.mj_kinematics(m,d)
        grip = d.body("gripper")
        tcp = grip.xpos+grip.xmat.reshape(3,3)@offset
        return np.r_[tcp-target,.12*(q[1:].sum()-np.pi/2+tilt)]
    initial = [-yaw,-.35,.35,1.25] if tilt else [-yaw,-.1,.5,1.15]
    result = least_squares(residual,initial,bounds=(lo[:4]+.01,hi[:4]-.01),max_nfev=35,gtol=1.e-10)
    err = float(np.linalg.norm(result.fun[:3]))
    if err>.0005 or abs(result.fun[3])>.00025:
        return None
    return np.r_[result.x,.047,OPEN],err


def layout(mj,m,seed):
    rng = np.random.default_rng(seed)
    d = mj.MjData(m)
    def draw(rmin,rmax):
        angle = rng.uniform(-1.28,1.28)
        return rng.uniform(rmin,rmax)*np.array([np.cos(angle),np.sin(angle)])
    for attempt in range(1,201):
        center = draw(.177,.248)
        angle = float(np.arctan2(center[1],center[0]))
        R = rotation(angle)
        drops = center+np.array(SLOTS)@R.T
        release = [ik(mj,m,d,pt,.102,k,.42) for k,pt in enumerate(drops)]
        if any(p is None for p in release):
            continue
        loc,plans,errs = [],[],[]
        for k in range(len(ITEMS)):
            for _ in range(75):
                xy = draw(.172,.276)
                radius = .079 if k==0 else .042
                if np.linalg.norm(np.maximum(abs(R.T@(xy-center))-BINSIZE,0)) < radius+.015:
                    continue
                if any(np.linalg.norm(xy-pt)<radius+(.077 if i==0 else .04) for i,pt in enumerate(loc)):
                    continue
                inset = xy*(1-.003/np.linalg.norm(xy))
                grip = ik(mj,m,d,inset,[.016,.016,.020,.017][k],k,0.)
                pre = ik(mj,m,d,inset,.045,k,0.)
                high = ik(mj,m,d,xy,LIFT,k,.44)
                out = ik(mj,m,d,drops[k],.121,k,.50)
                if any(p is None for p in (grip,pre,high,out)):
                    continue
                loc.append(xy)
                solutions = [high,pre,grip,out,release[k]]
                plans.append([p[0] for p in solutions])
                errs.extend([p[1] for p in solutions])
                break
            if len(loc)!=k+1:
                break
        if len(loc)==len(ITEMS):
            return dict(seed=seed,bin_xy=center.tolist(),bin_yaw=angle,targets=drops.tolist(),
                        objects_xy=np.array(loc).tolist(),attempts=attempt,max_ik_mm=max(errs)*1000),plans
    raise RuntimeError(f"No reachable layout for seed {seed}")


def place(mj,m,d,scene,qa,ua):
    mj.mj_resetData(m,d)
    angle = scene["bin_yaw"]
    m.body("bin").pos[:2] = scene["bin_xy"]
    m.body("bin").quat[:] = [np.cos(angle/2),0,0,np.sin(angle/2)]
    for k,(n,xy) in enumerate(zip(ITEMS,scene["objects_xy"],strict=True)):
        a = np.arctan2(xy[1],xy[0])
        d.joint(n+"_free").qpos[:] = [*xy,HALF[k,2]+.0005,np.cos(a/2),0,0,np.sin(a/2)]
    d.qpos[qa] = d.ctrl[ua] = np.array([0.,-1.03,1.03,.60,.047,OPEN])
    mj.mj_forward(m,d)


def drive(plans):
    current = np.array([0.,-1.03,1.03,.60,.047,OPEN])
    home = current.copy()
    actions,events = [],[]
    def go(q, jaw, steps,stage):
        nonlocal current
        q = q.copy()
        q[-1] = jaw
        n = max(steps,int(np.ceil(30*1.6*max(abs(q-current))/2.0)))
        t = np.arange(1,n+1)[:,None]/n
        events.append((len(actions),stage))
        actions.extend(current+(q-current)*(3*t*t-2*t**3))
        current=q
    go(home,OPEN,12,"ready")
    for k,(high,pre,grip,out,drop) in enumerate(plans):
        close = (WIDTH[k]-.0092-.0024)/.071
        def move(target,opening,steps,stage):
            go(target,opening,steps,str(k)+"_"+stage)
        move(high,OPEN,32,"approach")
        move(pre,OPEN,22,"lower")
        move(grip,OPEN,15,"lower")
        move(grip,OPEN,6,"settle")
        move(grip,close,16,"grasp")
        move(grip,close,42,"grasp")
        move(pre,close,17,"lift")
        move(high,close,26,"lift")
        move(out,close,36,"transfer")
        move(drop,close,12,"place")
        move(drop,OPEN,15,"release")
        move(drop,OPEN,42,"release")
        move(out,OPEN,14,"withdraw")
    go(home,OPEN,34,"return")
    go(home,OPEN,30,"settled")
    return np.array(actions),events


def evaluate(mj,m,scene,actions):
    qa,ua,lo,hi = sim.indices(mj,m)
    assert np.all((actions>=lo)&(actions<=hi))
    d = mj.MjData(m)
    place(mj,m,d,scene,qa,ua)
    ids = np.array([m.body(n).id for n in ITEMS])
    arm = {m.body(k).id for k in ("gripper","moving_jaw_so101_v1")}
    table,bin_id = m.geom("table").id,m.body("bin").id
    frames = [d.qpos.copy()]
    R = rotation(scene["bin_yaw"])
    inside,contacts,z,velocity = [],[],[],[]
    hits = dict(bin=0,table=0)
    prev = d.xpos[ids].copy()
    for action in actions:
        d.ctrl[ua]=action
        mj.mj_step(m,d,nstep=SUBSTEPS)
        mj.mj_forward(m,d)
        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
        frames.append(d.qpos.copy())
        pos = d.xpos[ids]
        z.append(pos[:,2].copy())
        velocity.append(np.linalg.norm(pos-prev,axis=1)*30)
        prev = pos.copy()
        rel = (pos[:,:2]-scene["bin_xy"])@R
        # Check projected dimensions in bin coordinates, including the folded frames.
        half = np.abs(d.xmat[ids].reshape(4,3,3).transpose(0,2,1)[:,:,:2]@R)
        ext = np.einsum("ij,ijk->ik",HALF,half)
        inside.append(np.all(np.abs(rel)+ext<=np.array(BINSIZE)+.001,axis=1)&(pos[:,2]>.003)&(pos[:,2]<obj.HEIGHT))
        touches=[set() for n in ITEMS]
        hit=set()
        for ga,gb in d.contact.geom:
            for a,b in ((ga,gb),(gb,ga)):
                body = m.geom_bodyid[a]
                if body not in arm:
                    continue
                if m.geom_bodyid[b]==bin_id:
                    hit.add("bin")
                if b==table:
                    hit.add("table")
                for i,idx in enumerate(ids):
                    if m.geom_bodyid[b]==idx:
                        touches[i].add(body)
        contacts.append([len(s) for s in touches])
        for label in hit:
            hits[label]+=1
    contacts,z,velocity,inside = map(np.array,(contacts,z,velocity,inside))
    good = inside & (contacts==0) & (velocity<.04)
    success = good[-15:].all(axis=0)
    lifted = (z>HALF[:,2]+.025)&(contacts==2)
    grasp = (lifted[2:] & lifted[1:-1] & lifted[:-2]).any(0)
    assert abs(d.time-len(actions)/30)<1e-6
    return dict(steps=len(actions),seconds=d.time,grasp=grasp.tolist(),max_z_mm=(z.max(0)*1000).tolist(),
                contact_frames=(contacts==2).sum(0).tolist(),placed=success.tolist(),
                success=bool((success & grasp).all()),hand_contacts=hits,
                final_pos=pos.tolist()), np.asarray(frames)


def main():
    started = perf_counter()
    path, = INPUT.rglob("scene_check.json")
    assert digest(path)==replay.SCENE
    root=path.with_name("sim_assets")
    for f,val in json.loads(path.read_text())["files"].items():
        assert digest(root/f)==val
    mj,cal=sim.runtime(root)
    m=obj.build(mj,root)
    rows,tracks=[],[]
    for seed in SEEDS:
        scene,plans=layout(mj,m,seed)
        controls,events=drive(plans)
        scores,poses=evaluate(mj,m,scene,controls)
        print(seed,scene,scores,flush=True)
        rows.append(dict(scene=scene,events=events,scores=scores))
        tracks.append(poses.round(6).tolist())
    data=dict(source_sha256=digest(Path(__file__)),geometry_sha256=digest(Path(obj.__file__)),
              reference=replay.SCENE,revision=sim.REV,mujoco=mj.__version__,numpy=np.__version__,
              items=ITEMS,fps=30,substeps=SUBSTEPS,episodes=rows,seconds=perf_counter()-started)
    (OUT/"pick.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    with gzip.open(OUT/"pose_plot.json.gz","wt") as f:
        json.dump(dict(results=data,curves=tracks),f,separators=(",",":"),allow_nan=False)


if __name__=="__main__":
    main()
