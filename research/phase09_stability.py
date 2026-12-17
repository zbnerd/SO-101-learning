"""Paired, no-motion contact diagnostics on Kaggle CPU. No state resets after release."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import phase09_table as scene
from phase09_table import h

NAMES = ("pen", "yellow_tube")
MODES = ("original", "zero_gap", "torsion", "rolling", "rolling_1mm")
OUT = h.OUT


def prop(name, seed):
    rng = np.random.default_rng(seed)
    xy = h.sample(seed, "single")["objects_xy"][1]
    return scene.prop(name, xy, int(rng.integers(7)), rng.uniform(-np.pi, np.pi))


def material(t, name, mode):
    assert mode in MODES and name in NAMES
    ids = t.geoms[name]
    t.m.geom_condim[ids] = {"torsion":4, "rolling":6, "rolling_1mm":6}.get(mode, 3)
    t.m.geom_friction[ids,2] = .001 if mode == "rolling_1mm" else .0001


def place(t, layout, mode):
    t.place(layout)
    if mode == "zero_gap":
        for obj in layout:
            if obj["name"] in NAMES:
                t.d.joint(obj["name"]+"_free").qpos[2] -= .0005
        t.mj.mj_forward(t.m,t.d)


def trial(t, name, mode, split, seed, curves):
    mj, m, d = t.mj, t.m, t.d
    t.configure(seed, False)
    material(t, name, mode)
    place(t, [prop(name, seed)], mode)
    body = d.body(name)
    start = body.xpos.copy()
    table = m.geom("table").id
    item, = t.geoms[name]
    root = m.body("base").id
    axis = d.geom_xmat[item].reshape(3,3)[:2,2].copy()
    normal = np.array([-axis[1],axis[0]])
    first, dim, roll, first_move, robot = None, None, None, None, False
    values = []
    for frame in range(1,121):
        mj.mj_step(m,d,nstep=h.obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert not d.warning.number.any()
        pair = d.contact.geom
        if d.ncon:
            robot |= bool(np.any(m.body_rootid[m.geom_bodyid[pair]] == root))
        ids = np.flatnonzero(((pair==item).any(1)) & ((pair==table).any(1)))
        if len(ids) and first is None:
            first = frame
            dim = int(d.contact.dim[ids[0]])
            roll = float(d.contact.friction[ids[0],3])
        delta = (body.xpos-start)*1000
        shift = np.linalg.norm(delta)
        if first_move is None and shift>2:
            first_move = frame
        speed = np.linalg.norm(d.joint(name+"_free").qvel[3:])
        values.append([*delta,shift,delta[:2]@axis,delta[:2]@normal,speed,len(ids)])
        if split=="validation" and seed%100==0:
            curves.append(dict(name=name, mode=mode, seed=seed, frame=frame, shift_mm=shift,
                               z_mm=delta[2], spin_rad_s=speed, contacts=len(ids)))
    x = np.array(values)
    y = x[:90]
    maximum = y[:,3].max()
    assert dim is not None
    return dict(split=split, name=name, seed=seed, mode=mode, dim=dim, roll_m=roll, first_contact=first,
                first_over_2=first_move, peak_mm=maximum, peak_xy_mm=np.linalg.norm(y[:,:2],axis=1).max(),
                max_drop_mm=-y[:,2].min(), along_mm=abs(y[:,4]).max(), across_mm=abs(y[:,5]).max(),
                max_spin_rad_s=y[:,6].max(), contacts_mean=y[:,7].mean(), initial_s_mm=x[:30,3].max(),
                after_1s_mm=np.linalg.norm(x[30:,:3]-x[29,:3],axis=1).max(), robot_touch=int(robot),
                passed=int(maximum<=2 and not robot))


def main():
    start = perf_counter()
    t, records, curves = scene.Table(), [], []
    prior, = h.INPUT.rglob("idle.csv")
    with prior.open() as f:
        old = {int(r["seed"]):float(r["idle_mm"]) for r in csv.DictReader(f)
               if r["stage"]=="solo" and r["request"] in NAMES}
    assert len(old)==20
    for name, offset in zip(NAMES,(970900,971600),strict=True):
        for j in range(10):
            records.append(trial(t,name,"original","replay",offset+j,curves))
    residual = max(abs(r["peak_mm"]-old[r["seed"]]) for r in records)
    print("old idle max difference mm",residual,flush=True)
    for mode in MODES:
        group = [trial(t,name,mode,"validation",1010000+100*i+j,curves)
                 for i,name in enumerate(NAMES) for j in range(10)]
        records.extend(group)
        print(mode, sum(r["passed"] for r in group), max(r["peak_mm"] for r in group),flush=True)
    choice = next((mode for mode in MODES if all(r["passed"] for r in records
                   if r["split"]=="validation" and r["mode"]==mode)),None)
    print("locked",choice,flush=True)
    for mode in dict.fromkeys(["original",choice]):
        if mode is not None:
            records.extend(trial(t,name,mode,"test",1020000+100*i+j,curves)
                           for i,name in enumerate(NAMES) for j in range(20))
    confirmed = [name for name in NAMES if choice and sum(r["passed"] for r in records
                 if r["name"]==name and r["split"]=="test" and r["mode"]==choice)==20]
    h.write("stability.csv",records)
    h.write("onset.csv",curves)
    result = dict(choice=choice, confirmed=confirmed, elapsed=perf_counter()-start, replay_mm=residual,
                  source=h.digest(Path(__file__)), previous=h.digest(prior), csv=h.digest(OUT/"stability.csv"),
                  mujoco=t.mj.__version__, numpy=np.__version__, timestep=float(t.m.opt.timestep))
    (OUT/"stability.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
