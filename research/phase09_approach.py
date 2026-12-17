"""Read existing Phase 9c sensor exports. No simulation or model calls."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).resolve().parents[1]/"results"
PULSE = RES/"phase09-pulse-v1"
FIG = RES.parent/"figures/phase09"
SEEDS = (11,23,37,53,71)
ITEMS = ("glasses","block","can","brick")
HANDS = ("gripper","moving_jaw_so101_v1")
FPS = 30


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def first(mask,offset=0):
    ids = np.flatnonzero(mask)
    return int(ids[0])+offset if ids.size else None


def endpoints(d,xy,q,time,grid,gap):
    assert len(d)==len(xy)==len(q)==len(time)
    near = first(d<.05)
    close = first(q<.1)
    t = int(np.flatnonzero(time==15)[0])
    return dict(d_05s_mm=1000*d[t],xy_05s_mm=1000*xy[t],
                close_frame=None if close is None else time[close],
                d_close_mm=None if close is None else 1000*d[close],
                near_frame=None if near is None else time[near],
                jaw_near=None if near is None else q[near],
                gap_near_mm=None if near is None else np.interp(q[near],grid,gap))


def original(kind,seed,axes,vmax,wmin,grid,gap):
    wd = RES/"phase09_telemetry"/kind/f"seed_{seed}"
    joints,actions,jaw,items = [read(wd/f"{k}.csv") for k in ("joints","actions","gripper","objects")]
    assert len(joints)==len(jaw)==1441 and len(actions)==1440 and len(items)==4*len(jaw)
    for table in (joints,jaw,actions):
        assert all(int(r["frame"])==t for t,r in enumerate(table))
    assert all(int(r["frame"])==i//4 for i,r in enumerate(items))
    q = np.array([[float(r["q_rad_"+k]) for k in axes] for r in joints])
    u = np.array([[float(r["applied_rad_"+k]) for k in axes] for r in actions])
    error = np.rad2deg(u-q[:-1])
    step = np.rad2deg(np.diff(q,axis=0))
    ratio = abs(np.diff(q,axis=0))*FPS/vmax
    t = first(ratio.max(1)>1)
    i = ratio[t].argmax()
    native,sim = [first([any(float(r[k]) for k in r if k.startswith(prefix)) for r in actions])
                  for prefix in ("native_clip_","sim_clip_")]
    contacts = np.zeros((1441,2,4),bool)
    force = None
    for r in read(wd/"contacts.csv"):
        a,b = r["body_a"],r["body_b"]
        if float(r["fn_N"])<=0:
            continue
        ix = int(r["frame"])
        if {a,b}-{"world","bin",*ITEMS} and force is None:
            force = ix
        for hand,item in ((a,b),(b,a)):
            if hand in HANDS and item in ITEMS:
                contacts[ix,HANDS.index(hand),ITEMS.index(item)] = True
    both = contacts.any(2).all(1)
    same = contacts.all(1)
    assert np.array_equal(both,[float(r["fixed_object_N"])>0 and float(r["moving_object_N"])>0 for r in jaw])
    tcp = np.array([[float(r["tcp_"+a+"_m"]) for a in "xy"] for r in jaw])
    centers = np.array([[float(r[a+"_m"]) for a in "xy"] for r in items]).reshape(-1,4,2)
    xy = np.linalg.norm(centers-tcp[:,None],axis=-1).min(1)
    d = np.array([float(r["tcp_distance_m"]) for r in items]).reshape(-1,4).min(1)
    angle = np.array([float(r["jaw_rad"]) for r in jaw])
    row = dict(model=kind,seed=seed,start_mm=1000*d[0],start_xy_mm=1000*xy[0],
               both_frames=int(both.sum()),same_frames=int(same.any(1).sum()),
               same_pairs=int((same[1:]&same[:-1]).sum()),
               **endpoints(d,xy,angle,np.arange(len(q)),grid,gap))
    wrist = float(joints[3]["q_native_wrist_flex"])
    onset = dict(model=kind,seed=seed,first_speed=t+1,axis=axes[i],speed_rad_s=abs(q[t+1,i]-q[t,i])*FPS,
                 train_abs_max=vmax[i],ratio=ratio[t,i],first_native=native,first_sim=sim,
                 first_robot_force=force,wrist_100ms=wrist,below_validation=int(wrist<wmin))
    steps = [dict(model=kind,seed=seed,frame=j,target_rms_deg=np.mean(error[j]**2)**.5,
                  move_rms_deg=np.mean(step[j]**2)**.5,previous_dot_deg2=step[j-1]@error[j] if j else None,
                  passed_target=int((step[j]-error[j])@error[j]>0)) for j in range(4)]
    return row,onset,steps


def corrected(folder,label,seed,grid,gap):
    local = label.startswith("local_")
    name = label[-1]
    path = PULSE/f"{name}.json" if local else next(RES.glob(f"phase09-ablation-*-v1/{name}.json"))
    metadata = json.loads(path.read_text())
    entry, = [r for r in metadata["episodes"] if r["seed"]==seed]
    file = (PULSE if local else folder)/entry["file"]
    assert hashlib.sha256(file.read_bytes()).hexdigest()==entry["sha256"]
    r = np.genfromtxt(file,names=True,delimiter=",")
    assert len(r)==1440 and np.allclose(r["next_s"],np.arange(1,1441)/FPS)
    d = np.stack([r[f"distance_{i}"] for i in range(4)])
    dz = np.stack([r[f"height_{i}"]-r["tcp_2"] for i in range(4)])
    xy = np.sqrt(np.maximum(0.,d**2-dz**2)).min(0)
    q = r["q_next_5"]
    assert q.min()>=grid.min() and q.max()<=grid.max()
    return dict(label=label,seed=seed,**endpoints(d.min(0),xy,q,np.arange(1,1441),grid,gap),
                min_gap_mm=np.interp(q,grid,gap).min(),median_gap_mm=np.median(np.interp(q,grid,gap)),
                both_same=entry.get("both_same"),hit=entry["hit"],grasp=sum(entry["grasp"]))


def main(folder):
    src = RES/"phase09-response-v1"
    meta = json.loads((src/"response.json").read_text())
    vmax = meta["train"]["real"]["speed_rad_s"]["abs_max"][:5]
    low = json.loads((RES/"phase09-initial-v1/initial.json").read_text())["stats"]["val_min"][3]
    grid,gap,_ = np.loadtxt(folder/"pad.csv",delimiter=",",skiprows=1).T
    base,onsets,steps = [],[],[]
    for kind in ("bc","diffusion","hybrid","act"):
        for seed in SEEDS:
            row,onset,feedback = original(kind,seed,meta["axes"][:5],vmax,low,grid,gap)
            base.append(row)
            onsets.append(onset)
            steps.extend(feedback)
    write(src/"first_speed.csv",onsets)
    write(src/"feedback.csv",steps)
    write(src/"approach.csv",base)
    labels = [*"ABCDEFG"]+[f"local_{k}" for k in "FJ" if (PULSE/f"{k}.json").is_file()]
    corrected_rows = [corrected(folder,k,seed,grid,gap) for k in labels for seed in SEEDS]
    write(src/"approach_servo.csv",corrected_rows)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for row in base:
        axes[0].plot([0,.5],[row["start_xy_mm"],row["xy_05s_mm"]],"o-",alpha=.45,lw=1)
    axes[0].set(xlabel="Time (s)",xticks=[0,.5],ylabel="Nearest center in XY (mm)")
    for i,row in enumerate(base):
        axes[1].scatter(row["close_frame"]/FPS,i,color="#ad4912",label="Jaw <0.1 rad" if i==0 else None)
        if row["near_frame"] is not None:
            axes[1].scatter(row["near_frame"]/FPS,i,color="#087e80",label="Center <50 mm" if i==0 else None)
    axes[1].set(xlabel="Time (s)",ylabel="Policy × seed index")
    axes[1].legend(fontsize=8)
    for i,k in enumerate(labels):
        axes[2].scatter([i]*5,[r["xy_05s_mm"] for r in corrected_rows if r["label"]==k],alpha=.7)
    axes[2].set(xticks=range(len(labels)),xticklabels=[k.replace("local_","L-") for k in labels],
                xlabel="BC condition (L = local)",ylabel="XY at 0.5 s (mm)")
    fig.savefig(FIG/"approach.png",dpi=135)


if __name__=="__main__":
    main(Path(sys.argv[1]))
