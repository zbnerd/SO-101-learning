"""Private diagnostic. No policy, hardware, learning, control commands or physics rollouts."""
from copy import copy
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import phase09_four as four
from phase09_gates_probe import rig,layout,cam,h

PLAN=json.loads(Path("allocation.json").read_text())
ROOT=Path("/kaggle/input")


def stats(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return dict(brightness=float(gray.mean()),contrast=float(gray.std()),
                sharpness=float(cv2.Laplacian(gray,cv2.CV_32F).var()))


def measured():
    source,=ROOT.rglob("train_rgb.npz")
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==PLAN["input"]
    with np.load(source,allow_pickle=False) as data:
        meta=data["meta"]
        images=data["rgb"][meta[:,2]==0]
    assert len(images)==PLAN["count"]
    return [stats(image) for image in images]


def describe(rows):
    return {key:np.percentile([r[key] for r in rows],[5,50,95]).tolist()
            for key in ("brightness","contrast","sharpness")}


def clone_probe(t,row):
    # A static forward calculation on a copy tests parameter application, not manipulation.
    m=copy(t.m)
    mj=t.mj
    block=m.body("block").id
    u=t.ua[5]
    v=t.va[5]
    assert m.opt.timestep==t.m.opt.timestep==0.00166667  # Archived MJCF serialization, phase09-pair-v1/dev/run.json
    rng=np.random.default_rng(row["seed"]+203)
    factors=rng.uniform(.8,1.2,6)
    f=dict(zip(("mass","surface","damping","frictionloss","gain","pad_tc"),factors.tolist()))
    m.body_mass[block]*=f["mass"]
    m.body_inertia[block]*=f["mass"]
    m.geom_friction[t.geoms["block"],0]*=f["surface"]
    m.dof_damping[v]*=f["damping"]
    m.dof_frictionloss[v]*=f["frictionloss"]
    m.actuator_gainprm[u,0]*=f["gain"]
    m.actuator_biasprm[u,1]*=f["gain"]
    m.geom_solref[t.pads,0]*=f["pad_tc"]
    d=mj.MjData(m)
    mj.mj_setConst(m,d)
    d.qpos[:]=t.d.qpos
    d.qvel[:]=t.d.qvel
    d.ctrl[:]=t.d.ctrl
    mj.mj_forward(m,d)
    assert np.isfinite(d.qacc).all() and d.time==0 and not np.any(d.warning.number)
    return dict(**row,**f,base_mass=float(t.m.body_mass[block]),mass_kg=float(m.body_mass[block]),
                nominal_friction=float(t.m.dof_frictionloss[v]),applied_friction=float(m.dof_frictionloss[v]),
                dt=m.opt.timestep,simulated_steps=0,commands=0,calibrated=0)


def main():
    train=describe(measured())
    samples=[]
    probes=[]
    with rig() as (t,r,_,_):
        m=t.m
        fovy=m.cam_fovy[t.top]
        direction=m.light_dir.copy()
        rgba=m.mat_rgba.copy()
        for row in PLAN["jobs"]["domain"]:
            seed=row["seed"]
            scene=layout(row)
            for mode in ("base","visual","stress"):
                rng=np.random.default_rng(seed+120)
                m.cam_fovy[t.top]=fovy
                m.light_dir[:]=direction
                m.mat_rgba[:]=rgba
                t.configure(seed,mode!="base")
                objects=scene.props(cam.scene.prop)
                if mode!="base":
                    for obj in objects:
                        obj.update(color=int(rng.integers(7)),material=rng.choice(["cloth","gloss"]),
                                   scale=float(rng.uniform(.90,1.03)))
                    objects[0]["angle"]=float(rng.uniform(-np.pi,np.pi))
                t.place(objects)
                alpha=1.
                sigma=0.
                if mode=="stress":
                    m.cam_fovy[t.top]*=float(rng.uniform(.91,1.09))
                    vec=direction+rng.normal(0,.11,direction.shape)
                    m.light_dir[:]=vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1.e-6)
                    mat=np.unique(m.geom_matid[t.geoms[scene.shape]])
                    assert np.all(mat>=0)
                    alpha=float(rng.uniform(.28,.72))
                    m.mat_rgba[mat,3]=alpha
                    sigma=float(rng.uniform(1.,5.))
                    t.mj.mj_forward(m,t.d)
                rgb,z,c,ids=four.sense(t.mj,m,t.d,t.opts,r,"top",True)
                rgb=cv2.resize(rgb,(128,96),interpolation=cv2.INTER_AREA)
                if sigma:
                    blurred=cv2.GaussianBlur(rgb,(3,3),.75)
                    rgb=np.clip(blurred+rng.normal(0,sigma,blurred.shape),0,255).astype(np.uint8)
                metrics=stats(rgb)
                samples.append(dict(**row,**metrics,mode=mode,shape=scene.shape,alpha=alpha,
                                    fovy=float(m.cam_fovy[t.top]),noise=sigma,
                                    visible_px=int(np.isin(ids,t.geoms[scene.shape]).sum()),
                                    brightness_in_range=int(train["brightness"][0]<=metrics["brightness"]<=train["brightness"][2])))
                if mode=="base":
                    probes.append(clone_probe(t,row))
        version=t.mj.__version__
    h.write("appearance.csv",samples)
    h.write("clones.csv",probes)
    summary=dict(real_train=train,images=PLAN["count"],mujoco=version,optimizer_steps=0,commands=0)
    for key in ("base","visual","stress"):
        items=[r for r in samples if r["mode"]==key]
        summary[key]=dict(describe(items),n=len(items),brightness_in_range=sum(r["brightness_in_range"] for r in items))
    (h.OUT/"domain.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
