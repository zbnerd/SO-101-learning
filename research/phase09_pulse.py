"""Local CPU fallback. A first-step command intervention and a paired H8 counterfactual."""
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import mujoco as mj

import phase09_initial as init
from phase09_initial import live, sim, pick, obj, digest, replay

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/"results"
OUT = RES/"phase09-pulse-v1"
FIG = ROOT/"figures/phase09"
KINDS = ("bc","diffusion","hybrid","act")
LEVELS = (0.,.25,.5,.75,1.)


def setup():
    torch.set_num_threads(1)
    # Use only the verified local scene cache and temporarily staged checkpoint files.
    cache = Path(os.environ["CACHE9"])
    assert digest(cache/"lerobot_calibration.py")==sim.CAL
    sys.path.insert(0,str(cache))
    import lerobot_calibration as cal
    root = Path.home()/".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"/sim.REV
    scene = RES/"phase09-scene-check-v1/scene_check.json"
    layouts = RES/"phase09-pick-v3/pick.json"
    card = RES/"phase09-bc-hybrid-v2/policy.json"
    assert mj.__version__=="3.3.7" and digest(scene)==replay.SCENE
    assert digest(layouts)==live.LAYOUTS and digest(card)==live.POLICY
    for f,h in json.loads(scene.read_text())["files"].items():
        if f.startswith("robotstudio_so101/") and f.endswith((".xml",".stl")):
            assert digest(root/f)==h
    model = obj.build(mj,root,circular=True)
    model.vis.quality.offsamples = 1
    model.geom_rgba[np.isin(model.geom_group,[3,4])] = [.14,.61,.65,1.]
    opts = mj.MjvOption()
    opts.sitegroup[:] = 0
    opts.geomgroup[2:5] = (0,1,1)
    scenes = [r["scene"] for r in json.loads(layouts.read_text())["episodes"]]
    assert tuple(s["seed"] for s in scenes)==pick.SEEDS
    live.INPUT = live.models.INPUT = cache
    weights = {k:live.load(k,json.loads(card.read_text())) for k in ("bc","diffusion","act")}
    for kind,(_,_,info) in weights.items():
        file, = RES.glob(f"phase09-roll-*-v1/{kind}.json")
        assert info==json.loads(file.read_text())["weights"][kind]
    OUT.mkdir(exist_ok=True)
    return model,opts,scenes,weights,cal


@torch.inference_mode()
def jaw():
    """Paired 48 s runs on the same CPU renderer. Preserve the original telemetry."""
    import phase09_servo as servo
    m,opts,scenes,weights,cal = setup()
    servo.OUT = OUT
    src = RES/"phase09-response-v1/response.json"
    assert digest(src)==servo.RESPONSE
    response = json.loads(src.read_text())
    limits = tuple(np.array(response[k]) for k in ("velocity_cap","accel_cap"))
    config = dict(kv=4,delay=3,arm_only=True)
    servo.resp.configure(mj,m,cal,config)
    g = m.actuator("gripper").id
    with mj.Renderer(m,height=96,width=128) as renderer:
        for label,force in (("F",.6),("J",1.2)):
            start = perf_counter()
            m.actuator_forcerange[g] = [-force,force]
            mj.mj_setConst(m,mj.MjData(m))
            data = dict(source=digest(Path(__file__)),servo=digest(Path(servo.__file__)),scene=replay.SCENE,
                        settings=dict(**config,jaw_force_limit=force),weights=weights["bc"][2],label=label,
                        layouts=live.LAYOUTS,steps=live.STEPS,fps=30,axes=sim.NAMES,items=obj.ITEMS,
                        mujoco=mj.__version__,numpy=np.__version__,torch=str(torch.__version__),
                        backend=os.environ["MUJOCO_GL"],episodes=[])
            for scene in scenes:
                row,r = servo.trial(mj,cal,m,renderer,opts,dict(scene=scene),weights,config,limits,label)
                close = init.first(r["q_next"][:,5]<.1)
                near = init.first(r["distance"].min(1)<.05)
                row.update(d_05s_mm=float(1000*r["distance"][14].min()),
                           xy_05s_mm=float(1000*r["distance_xy"][14].min()),
                           first_close=None if close is None else close+1,
                           d_close_mm=None if close is None else float(1000*r["distance"][close].min()),
                           first_near=None if near is None else near+1,
                           jaw_near=None if near is None else float(r["q_next"][near,5]),
                           both_same=int(r["same_load"].any(1).sum()))
                data["episodes"].append(row)
                print(label,row["seed"],row["first_close"],row["first_near"],perf_counter()-start,flush=True)
            data["seconds"]=perf_counter()-start
            (OUT/f"{label}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def trial(m,cal,scene,renderer,opts,weights,kind,level):
    qa,ua,lo,hi = sim.indices(mj,m)
    d = mj.MjData(m)
    pick.place(mj,m,d,scene,qa,ua)
    noise = torch.randn(live.STEPS,8,6,generator=torch.Generator().manual_seed(live.models.NOISE))
    history = np.tile(replay.from_angles(cal,d.qpos[qa]),(9,1)).astype(np.float32)
    steps,counter = [],[]
    for t in range(4):
        q = d.qpos[qa]
        history[1:] = history[:-1].copy()
        history[0] = replay.from_angles(cal,q)
        rgb = live.observe(mj,renderer,opts,d)
        def target(x):
            desired = live.predict(kind,weights,x,rgb,noise[t:t+1],.2)
            return replay.to_angles(cal,[desired])[0]
        raw = target(history)
        if t==1 and level==1:
            for h in LEVELS:
                # Only the five arm-history components change. Keep jaw, q1,
                # both rendered images and the full sampled noise tensor fixed.
                x = history.copy()
                x[1:,:5] = history[0,:5]+h*(history[1:,:5]-history[0,:5])
                if h==1:
                    x[:] = history
                counter.append(np.rad2deg((target(x)-q)[:5]).tolist())
            assert np.allclose(counter[-1],np.rad2deg((raw-q)[:5]),atol=1e-6)
        goal = np.clip(raw,lo,hi)
        if t==0:
            assert np.array_equal(raw,goal)
            goal[:5] = q[:5]+level*(goal[:5]-q[:5])
        d.ctrl[ua] = goal
        mj.mj_step(m,d,nstep=obj.SUBSTEPS)
        mj.mj_forward(m,d)
        assert not np.any(d.warning.number) and np.isfinite(d.qpos).all()
        steps.append(dict(q_rad=q.tolist(),target_rad=raw.tolist(),applied_rad=goal.tolist(),
                          move_deg=np.rad2deg(d.qpos[qa]-q).tolist(),contacts=int(d.ncon)))
    return dict(kind=kind,seed=scene["seed"],scale=level,steps=steps,counter_deg=counter)


def summarize(rows):
    def rms(x):
        return np.sqrt(np.mean(np.square(x),axis=(0,2)))
    table = []
    for kind in (*KINDS,"all"):
        subset = [r for r in rows if kind=="all" or r["kind"]==kind]
        counter = rms([r["counter_deg"] for r in subset if r["scale"]==1])
        for i,v in enumerate(LEVELS):
            cases = [r for r in subset if r["scale"]==v]
            motion = rms([[s["move_deg"][:5] for s in r["steps"]] for r in cases])
            raw = rms([[np.rad2deg(np.subtract(s["target_rad"],s["q_rad"])[:5])
                        for s in r["steps"]] for r in cases])
            table.append(dict(kind=kind,scale=v,n=len(cases),first_move=motion[0],
                              second_target=raw[1],second_move=motion[1],fourth_target=raw[3],
                              fourth_move=motion[3],history_only_second=counter[i]))
    with (OUT/"pulse.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for kind in KINDS:
        cases = [r for r in table if r["kind"]==kind]
        for ax,metric in zip(axes,("first_move","second_target","history_only_second")):
            ax.plot(LEVELS,[x[metric] for x in cases],"o-",label=kind)
    for ax,title in zip(axes,("Movement at step 1","New target at step 2","Target at step 2 | same q and RGB")):
        ax.set(title=title,xlabel="First target scale" if ax!=axes[-1] else "Arm history scale",ylabel="Arm RMS (deg)")
        ax.set_ylim(bottom=0)
    axes[0].legend()
    fig.savefig(FIG/"pulse.png",dpi=135)
    plt.close(fig)


@torch.inference_mode()
def main(mode):
    start = perf_counter()
    m,opts,scenes,weights,cal = setup()
    data = dict(source=digest(Path(__file__)),policy=digest(Path(live.__file__)),
                initial=digest(Path(init.__file__)),scene=replay.SCENE,layouts=live.LAYOUTS,
                weights={k:x[2] for k,x in weights.items()},noise=live.models.NOISE,alpha=.2,
                torch=str(torch.__version__),mujoco=mj.__version__,numpy=np.__version__,
                backend=os.environ["MUJOCO_GL"],axes=sim.NAMES,fps=30,substeps=obj.SUBSTEPS,
                levels=LEVELS,runs=[])
    stats = {k:np.array(v) for k,v in json.loads((RES/"phase09-initial-v1/initial.json").read_text())["stats"].items()}
    with mj.Renderer(m,height=96,width=128) as renderer:
        for scene in scenes:
            for kind in KINDS:
                if mode=="pulse":
                    for level in LEVELS:
                        data["runs"].append(trial(m,cal,scene,renderer,opts,weights,kind,level))
                elif mode=="feedback":
                    d = mj.MjData(m)
                    qa,ua,_,_ = sim.indices(mj,m)
                    pick.place(mj,m,d,scene,qa,ua)
                    past = np.tile(replay.from_angles(cal,d.qpos[qa]),(9,1))
                    for label in ("A","D"):
                        row,r = init.run(mj,m,cal,scene,renderer,opts,weights,stats,label,d.qpos[qa],past,kind)
                        row["trace"] = {k:r[k].tolist() for k in ("z","q_rad","raw","ctrl","q_next")}
                        data["runs"].append(row)
                else:
                    raise ValueError(mode)
                print(mode,scene["seed"],kind,perf_counter()-start,flush=True)
    if mode=="pulse":
        summarize(data["runs"])
    data["seconds"]=perf_counter()-start
    (OUT/f"{mode}.json").write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="jaw":
        jaw()
    else:
        main(sys.argv[1])
