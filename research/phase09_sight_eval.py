"""9q. Stage-specific validation, paired closed loops, post-hoc audit, compact replay."""
import json
import platform
import sys
from pathlib import Path
from time import sleep
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
import phase09_compare as compare
from phase09_active_layout import wide
from phase09_range_layout import scene, HISTORICAL
from phase09_range import measure, rig, parallel, h
from phase09_sight_task import Sight, OPTIONS, view, bins, cam

DEV = (3131000,3131006,3131018,3131010,3131013,3131016)
HARD = (3113001,3114003,3122006,3122015)


def matrix(args,seed,layout,case):
    t,r,p,model = args
    t.configure(seed,False)
    items = layout.props(cam.scene.prop)
    if case=="occupied":
        items.append(cam.scene.prop("second_block",layout.dest[:2],2))
    if case=="absent":
        items = items[:1]
    if case=="wrong":
        items[0] = cam.scene.prop("can",layout.cube[:2],2)
    if case=="duplicate":
        items.append(cam.scene.prop("second_block",[.30,.17],1))
    t.place(items)
    if case=="occupied":
        t.d.joint("second_block_free").qpos[2] = .018
        t.mj.mj_forward(t.m,t.d)
    cameras = ("top","minus","plus","front","wrist")
    packets = view.acquire(t,r,seed,0,cameras)
    if case=="partial":
        # A synthetic patch in each overhead depth stream covers half the intended footprint.
        for key in view.CAMERAS:
            packet = packets[key][0]
            xyz,_,_ = bins.cloud(packet)
            z,c = packet[0]["top"]
            x,y = (xyz[:,:,:2]-layout.dest[:2]).transpose(2,0,1)
            mask = (abs(x)<.08)&(y<.012)&(y>-.12)
            z[mask] *= .84
            packets[key] = (packet,bins.destination(packet),*view.points(packet),0.)
    for name,keys in view.SETS.items():
        fused,log = view.fuse(packets,keys)
        reg,log["pooled"] = view.pooled_fit(packets,keys)
        if reg:
            log["pooled_mm"] = 1000*np.linalg.norm(reg.center-layout.dest[:2])
        ready = 0
        if fused:
            b = fused[1][0]
            with view.shift(t,view.CAMERAS[log["selected"]]):
                obs,objects,status = cam.servo.initial(t,r,model,seed,"block")
                ready = int(obs is not None and len(objects)==2 and any(o.class_name==b.name for o in objects))
            log.update(err_mm=1000*np.linalg.norm(b.center-layout.dest[:2]),kind=b.name)
        yield dict(seed=seed,case=case,config=name,ready=ready,
                   **{k:x[1][1] for k,x in packets.items()},
                   **{k+"_pts":len(x[2]) for k,x in packets.items()},**log)


def jobs(job):
    if job=="sight-dev":
        for seed in DEV:
            for i,angle in enumerate((*OPTIONS,"both","adaptive")):
                yield "scan",seed,wide(seed,False),str(i),angle
        for seed in (*DEV,3131002,3131007,3131009):
            for mode in "ABCDE":
                yield "dev",seed,wide(seed,False),mode,None
    elif job=="sight-pilot":
        from phase09_active_layout import cases
        for seed in (*DEV,3131007,3131009,3131014,3131022,3131025,3131026,3131029):
            yield "dev",seed,wide(seed,False),"E",None
        for kind,seed,layout in cases():
            if kind=="edge" and seed in (3132002,3132003,3132010,3132011,3132018,3132019):
                for m in "ABE":
                    yield "edge",seed,layout,m,None
        for s in (3111002,3111003):
            yield "dev",s,scene("oA",s),"E",None
        for s in HISTORICAL:
            yield "dev",s,scene("3a",s,Path("pick.json")),"E",None
    elif job=="sight-link":
        for seed in (3131016,3131018):
            for method in "ABCDE":
                yield "link",seed,wide(seed,False),method,None
        for seed in (3131000,3131014,3131013,3131022,3131026):
            yield "dev",seed,wide(seed,False),"E",None
    elif job.startswith("sight-test"):
        from phase09_sight_protocol import layout, shard
        parts = (1,2,3) if job=="sight-test" else (int(job[-1]),)
        for part in parts:
            for g,s,method in shard(part):
                yield g,s,layout(g,s,Path("pick.json")),method,None
    else:
        raise ValueError(job)


def worker(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    job = sys.argv[1]
    rows,events,plans,looks,reads,matrix_rows = [],[],[],[],[],[]
    with rig() as args:
        t = args[0]
        if index==0:
            runtime = dict(job=job,mujoco=t.mj.__version__,python=platform.python_version(),
                           numpy=np.__version__,dt=t.m.opt.timestep,cameras=[
                               dict(name=t.m.camera(j).name,fovy=t.m.cam_fovy[j],
                                    pos=t.m.cam_pos[j].tolist(),quat=t.m.cam_quat[j].tolist())
                               for j in range(t.m.ncam)])
            (h.OUT/"runtime.json").write_text(json.dumps(runtime,indent=2))
        if job=="sight-dev":
            cases = [(s,wide(s,False),"clean") for s in (*DEV,3131002,3131007,3131009)]
            cases += [(s,scene({3113:"oC",3114:"oD",3122:"pB"}[s//1000],s),"hard") for s in HARD]
            cases += [(s,wide(s,False),case) for s in range(3134000,3134006)
                      for case in ("absent","partial","occupied","wrong","duplicate")]
            for seed,layout,case in cases[index::3]:
                matrix_rows.extend(matrix(args,seed,layout,case))
            h.write(f"matrix{index}.csv",matrix_rows)
        for group,seed,layout,method,scan in list(jobs(job))[index::3]:
            a = Sight(args,seed,method,scan)
            a.plan_compare = group=="dev" and method=="E"
            with patch.object(compare,"LIMIT",1800 if group=="long" else 900):
                row,ev = measure(a,layout,group,method)
            track = row["track"]
            obs = [i for i in a.readings if i["state"]=="OBSERVE"]
            row.update(home_clear=int(obs[0]["top"]=="clear"),seen=int(obs[-1]["why"]=="clear"),
                       moves=len(a.looks),arrivals=sum(x["arrived"] for x in a.looks),
                       travel_rad=sum(x["rad"] for x in a.looks if x["arrived"]),
                       move_s=sum(x["planned_s"] for x in a.looks if x["arrived"]),
                       acquired=a.rec.get("correct"),look_end=obs[-1]["stamp"],
                       pose_x=obs[-1].get("x"),pose_y=obs[-1].get("y"),
                       bin_kind=obs[-1].get("name"),look_clearance=min((x["min_mm"] for x in a.looks if x["arrived"]),default=None))
            row.update({k:v for k,v in a.rec.items() if k.startswith("arr_")})
            rows.append(row)
            events.extend(ev)
            for item in a.plan_rows:
                plans.append(dict(item,track=track,purpose="home"))
            for data,log in ((a.plans,plans),(a.looks,looks),(a.readings,reads)):
                log.extend(dict(track=track,**x) for x in data)
            h.write(f"w{index}.csv",rows)
    return rows,events,plans,looks,reads,matrix_rows


if __name__=="__main__":
    parallel(worker,("trials","events","plans","looks","readings","matrix"))
    with ZipFile(h.OUT/"replay.zip","w") as archive:
        for path in sorted(h.OUT.glob("*.npz")):
            with np.load(path) as raw:
                d = dict(raw)
            u = d.pop("commands")
            ends = np.minimum(np.arange(0,len(u),20)+20,len(u))
            d["command"] = u[ends-1]
            for field in ("q","velocity","command","cube","sensor","others"):
                d[field] = d[field].astype(np.float32)
            from io import BytesIO
            out = BytesIO()
            np.savez_compressed(out,**d)
            archive.writestr(path.name,out.getvalue())

    if sys.argv[1].startswith("sight-test"):
        # Keep the 600 Hz originals as one output. Only the 30 Hz replay is retrieved.
        from shutil import move
        with ZipFile(h.OUT/"full.zip","x") as all_steps:
            for src in sorted(h.OUT.glob("*.npz")):
                all_steps.write(src,src.name)
        with ZipFile(h.OUT/"full.zip") as all_steps:
            assert all_steps.testzip() is None
            assert len(all_steps.namelist())==len(list(jobs(sys.argv[1])))
            for name in all_steps.namelist():
                move(h.OUT/name,Path("/kaggle/temp")/name)
