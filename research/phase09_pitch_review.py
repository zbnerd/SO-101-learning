"""9v/w and 9x post-test. Verify remote receipts and score withheld masks.
No diagnostic state or geometry is ever injected into the official test jobs.
"""
import csv
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
import torch

import phase09_compare as compare
import phase09_pitch_roll as rollout
from phase09_expert import filehash
from phase09_expert_pack import unpack
from phase09_gates_chain import arm, state, MultiStart, cam, bins
from phase09_gates_axes import fit, passes
from phase09_gates_probe import h, rig, parallel, layout
from phase09_feedback import old
from phase09_carry_plan import connect, trajectory
from phase09_pitch_math import angle


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def archive(root,r):
    folder=root/r["path"]
    index=folder/"index.json"
    assert filehash(index)==r["index"] and json.loads(index.read_bytes())["sha256"]==r["payload"]
    data=dict(unpack(folder))
    assert index.stat().st_size+(folder/"payload.zst").stat().st_size==int(r["size"])
    assert sha256(data["manifest.json"]).hexdigest()==r["manifest"]
    meta=json.loads(data["manifest.json"])
    assert meta["complete"] and meta["split"]=="test" and meta["id"]==folder.name
    assert meta["physics"]==len(data["sensor/physics.npz"]["ctrl"])==int(r["samples"])
    assert meta["frames"]==len(data["sensor/control.npz"]["q"])==int(r["states"])
    return data


def playback(data,zipfile,track):
    """Reduced public FP32 traces must match the private double precision data after casting."""
    ctl=data["sensor/control.npz"]
    physics=data["sensor/physics.npz"]
    with np.load(BytesIO(zipfile.read(track+".npz")),allow_pickle=False) as reduced:
        for field,key in (("q","q"),("velocity","v"),("command","command")):
            assert np.array_equal(reduced[field],ctl[key].astype(np.float32)),(track,field)
        assert np.array_equal(reduced["state"],ctl["fsm"]),track
        last=np.minimum(np.arange(0,len(physics["ctrl"]),20)+20,len(physics["ctrl"]))-1
        assert np.array_equal(physics["ctrl"][last],ctl["command"]),track
        if len(last):
            forces=np.column_stack((physics["pad"],physics["load"]))[last]
            assert np.array_equal(forces.astype(np.float32),reduced["sensor"]),track
    return dict(replay_checked=1,commands=len(last),physics=len(physics["ctrl"]))


def host():
    # This reports the audit worker host only. It need not match the machine used for a trial.
    model=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")),None)
    limit=Path("/sys/fs/cgroup/cpu.max")
    return dict(cpu_model=model,affinity=len(os.sched_getaffinity(0)),
                cpu_max=limit.read_text().strip() if limit.exists() else None,workers=3)


def annotate(data,track):
    logs=[json.loads(x) for x in data["sensor.jsonl"].splitlines()]
    cameras={v["data"]["index"]:v["data"] for v in logs if v["kind"]=="camera"}
    results=[]
    previous=None
    for item in logs:
        if item["kind"]!="observation":
            continue
        obs=item["data"]
        k=obs["camera"]
        truth=data[f"truth/seg{k}.npz"]
        objects=obs["prediction"]
        masks=data[obs["source"]]
        cube=truth["block"]
        hits=[(int((cube&masks["mask"+str(j)]).sum()),j) for j in range(len(objects))]
        n,j=max(hits,default=(0,None))
        location=np.asarray(truth["block_pose"])[:3]
        record=dict(track=track,camera=k,tick=cameras[k]["step"],observed=len(objects),pixels=int(cube.sum()),
                    orphan=obs["unclassified"],overlap=n,ms=obs["latency_ms"],matched=int(n>0))
        if n:
            o=objects[j]
            pos=np.asarray(o["position"])
            record.update(name=o["class_name"],confidence=o["confidence"],status=o["status"],id=o["object_id"],
                changed=int(previous is not None and previous!=o["object_id"]),streak=o["streak"],
                front=int(o["confirmed"]),iou=n/int((cube|masks["mask"+str(j)]).sum()),
                xyz_mm=1000*np.linalg.norm(pos-location),bbox="|".join(map(str,o["bbox"])),
                x=pos[0],y=pos[1],z=pos[2],**dict(zip(("dx","dy","dz"),o["dimensions"])))
            previous=o["object_id"]
        results.append(record)
    return results


def clearance(t,data,shape):
    """30 Hz read-only geometry audit including terminal pose. No approval authority."""
    d=copy(t.d)
    m=t.m
    ids=np.asarray(old.robot_ids(m))
    obstacles=np.asarray(list(t.geoms[shape]),int)
    obstacles=obstacles[(m.geom_contype[obstacles]!=0)|(m.geom_conaffinity[obstacles]!=0)]
    radii=m.geom_rbound[ids,None]+m.geom_rbound[obstacles]
    best=np.inf
    time=data["sensor/control.npz"]["time"]
    result={}
    for stamp,q in zip(time,data["truth/replay.npz"]["qpos"]):
        d.qpos[:]=q
        t.mj.mj_fwdPosition(m,d)
        lower=np.linalg.norm(d.geom_xpos[ids,None]-d.geom_xpos[obstacles],axis=2)-radii
        for i,j in zip(*np.nonzero(lower<best)):
            if lower[i,j]>=best:
                continue
            a,b=int(ids[i]),int(obstacles[j])
            value=t.mj.mj_geomDistance(m,d,a,b,1.,None)
            if value<best:
                best=value
                result=dict(bin_mm=1000*value,at_s=stamp,link=m.body(int(m.geom_bodyid[a])).name,geom=a,other=b)
    assert result
    return result


def solve_grid(p,scene,seed):
    """Isolated Oracle endpoint tests. Compare starts, alternative tilt and cube symmetry."""
    mj,m,_,_,(qa,ua,*_)=p.empty
    from phase09_feedback import scenes,h as ref
    scenes.reset(mj,m,p.d,qa,ua,ref.sample(0,"empty"))
    xy=np.asarray(scene.cube[:2])
    jaw=arm.angle_for(p,.037)
    az=np.arctan2(xy[1],xy[0])
    start=np.r_[-az,-.35,.35,1.25,0.,jaw]
    starts=[start,(p.lo+p.hi)*.5,*[np.r_[start[:4],w,jaw] for w in (1.55,-1.55)]]
    attempts=[]
    for name,axes,tilts,initial in (("zero",[0],[0.],starts[:1]),("starts",[0],[0.],starts),
         ("angles",[0],[0.,.08,.16,.24,.32,.40,.48],starts),
         ("symmetry",[0,1,2,3],[0.,.08,.16,.24,.32,.40,.48],starts)):
        tic=perf_counter()
        trials=0
        result=dict(seed=seed,mode=name,pre=0,down=0,lift=0,dispatch=0)
        for axis in axes:
            yaw=scene.cube[2]+axis*np.pi/2
            for tilt in tilts:
                for i,q0 in enumerate(initial):
                    q,info=fit(p,q0,np.r_[xy,.068],yaw,jaw,tilt,reverse=True)
                    trials+=1
                    if not (passes(info) and info["contact_free"]):
                        continue
                    result["pre"]=1
                    down,j=fit(p,q,np.r_[xy,.018],yaw,jaw,0.,reverse=True)
                    if not (passes(j) and j["contact_free"]):
                        continue
                    result["down"]=1
                    closed=arm.angle_for(p,.0264)
                    for delta in tilts:
                        _,k=fit(p,down,np.r_[xy,.068],yaw,closed,delta,reverse=True)
                        if passes(k) and k["contact_free"]:
                            result.update(lift=1,axis=axis,start=i,tilt=tilt,delta=delta)
                            break
                    if result["lift"]:
                        break
                if result["lift"]:
                    break
            if result["lift"]:
                break
        attempts.append(dict(**result,entry_tries=trials,ms=1000*(perf_counter()-tic)))
    return attempts


def transfer(p,data,row):
    """Same recorded post-lift encoder anchor. Oracle destination. Keep link and payload envelopes."""
    controls=data["sensor/control.npz"]
    fs=controls["fsm"]
    indices=np.flatnonzero(fs=="LIFT")
    if not len(indices) or not int(row["hold"]):
        return []
    i=int(indices[0])
    j=int(indices[-1])+1
    k=np.flatnonzero(fs=="VERIFY_HOLD")
    if len(k):
        j=int(k[-1])+1
    closed=state(p,controls["q"][i])
    current=state(p,controls["q"][j])
    current.ctrl=controls["command"][j-1].copy()
    held=data["truth/contact.npz"]["cube"]
    pose=held[max(0,i*20-1)]
    z=pose[3:]
    axis=np.arctan2(2*(z[0]*z[3]+z[1]*z[2]),1-2*(z[2]**2+z[3]**2))
    target=arm.Target(pose[:2],axis,.028,.028)
    extent=np.array([.210,.210] if row["shape"]=="round_bin" else [.208,.182])
    b=bins.Bin(row["shape"],np.array([float(row["dest_x"]),float(row["dest_y"])]),
               extent,extent-.008,float(row["dest_yaw"]),.048,.004,1.,.004,"clear",1.,0)
    pl=MultiStart(p,current,closed,target,b,[])
    out=[]
    for name,budget in [("raised",0),("side",0),("rrt",64),("rrt",256)]:
        tic=perf_counter()
        pl.checks=0
        if budget:
            path,why,z=pl.waypoints("A",0,0)
            if path:
                path=connect(current.q,path[-1],pl.edge,np.random.default_rng(int(row["seed"])),p.lo,p.hi,budget)
                why="rrt" if path else "budget"
        else:
            path,why,z=pl.waypoints("B" if name=="raised" else "C",0,0)
        found=False
        if path:
            u=trajectory(current,path)
            found=all(pl.edge(a,b) for a,b in zip([current.q,*path],path))
            if not found:
                why="envelope"
            elif (arm.rates(current.ctrl,u)>arm.MAX_RATE).any() or (u<p.lo).any() or (u>p.hi).any():
                found=False
                why="limits"
        out.append(dict(track=row["track"],method=name,budget=budget,found=int(found),reason=why,checks=pl.checks,
                        ms=1000*(perf_counter()-tic),dispatch=0))
    return out


def worker(i):
    torch.set_num_threads(1)
    diagnostic=rollout.JOB=="review"
    rollout.ledger.ROOT=Path("/kaggle/temp/diagnostic")
    inputs={json.loads(f.with_name("runtime.json").read_text())["job"]:f.parent
            for f in h.INPUT.rglob("receipts.csv") if (f.parent/"blocks").is_dir()}
    assert set(inputs)==set(rollout.DATA["jobs"])
    logs,obs,grid,paths,extended=[],[],[],[],[]
    with rig() as args:
        t,r,p,model=args
        for job,items in rollout.DATA["jobs"].items():
            folder=inputs[job]
            assert filehash(folder/"trials.csv")==rollout.DATA["original"][job]
            assert filehash(folder/"receipts.csv")==rollout.DATA["receipts"][job]
            assert json.loads((folder/"runtime.json").read_text())["allocation"]==rollout.DATA["freeze"]
            bills={x["track"]:x for x in read(folder/"receipts.csv")}
            rows=read(folder/"trials.csv")
            replay=ZipFile(folder/"replay.zip")
            for item in items[i::3]:
                seed=item["seed"]
                group=[x for x in rows if int(x["seed"])==seed]
                assert {x["policy"] for x in group}==set(rollout.DATA["labels"])
                lost=not any(int(x["complete"]) for x in group)
                scene=layout(item)
                t.configure(seed,False)
                t.place(scene.props(cam.scene.prop))
                if diagnostic and lost:
                    grid.extend(solve_grid(p,scene,seed))
                compared=set()
                for x in group:
                    track=x["track"]
                    data=archive(folder,bills[track])
                    ctl=data["sensor/control.npz"]
                    steps=data["sensor/physics.npz"]
                    stats=clearance(t,data,x["shape"])
                    stats.update(playback(data,replay,track))
                    obs.extend(annotate(data,track))
                    stats.update(track=track,verified=1,common=int(lost),sigma_min=ctl["sv"].min(),
                                 packets=bills[track]["packets"],bytes=bills[track]["size"])
                    for stage in ("APPROACH","DESCEND","LIFT"):
                        idx=np.flatnonzero(ctl["fsm"][:-1]==stage)
                        if len(idx):
                            stats[stage.lower()+"_end_rad"]=angle(ctl["command"][idx[-1]])
                            stats[stage.lower()+"_delta"]=angle(ctl["command"][idx[-1]])-angle(ctl["command"][max(0,idx[0]-1)])
                    # Pre-dispatch refusals store a zero-row control array and no contact clock.
                    assert len(steps.get("time",()))==int(x["steps"])
                    if len(steps["ctrl"]):
                        stats.update(physics_wall_s=steps["wall"][-1],pad_mean=steps["pad"].mean())
                    logs.append(stats)
                    if diagnostic and lost and int(x["hold"]) and x["transfer"]!="1":
                        key=sha256(ctl["q"].tobytes()).hexdigest()
                        if key not in compared:
                            paths.extend(transfer(p,data,x))
                            compared.add(key)
                # A time counterfactual only changes a run that reached the ceiling.
                for x in group:
                    if diagnostic and lost and x["reason"]=="horizon":
                        with patch.object(compare,"LIMIT",1350):
                            res=rollout.run(args,dict(item,split="diagnostic"),x["policy"])
                        row=res[0][0]
                        assert row["initial"]==x["initial"]
                        extended.append(dict(row,limit=45,block=res[-1][0]["path"]))
                print("DONE",seed,flush=True)
            replay.close()
        if not i:
            info=dict(mujoco=t.mj.__version__,dispatch="horizon only" if diagnostic else False,hz=30,
                      job=rollout.JOB,allocation=rollout.DATA["freeze"],host=host())
            (h.OUT/"runtime.json").write_text(json.dumps(info))
    return logs,obs,grid,paths,extended


if __name__=="__main__":
    parallel(worker,("audit","detections","endpoints","reroute","extended"))
