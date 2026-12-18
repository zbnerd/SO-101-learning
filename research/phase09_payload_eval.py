"""Private CPU paired protocol. Keep 600 Hz originals remote, export 30 Hz trajectories."""
import json
from pathlib import Path
import sys
from time import sleep
from io import BytesIO
from zipfile import ZipFile
from shutil import move
import platform
import hashlib
import numpy as np
import torch
from phase09_range import rig,measure,h,parallel,read,identity,policy,train_context,CONTEXT
from phase09_payload_task import Task
from phase09_payload_protocol import cases,EXTRA,HISTORICAL,development,layout,fingerprint


def assignments(mode):
    if mode=="final":
        yield from cases()
    elif mode=="regression":
        for s in (*HISTORICAL,*EXTRA):
            group = ("old" if s in HISTORICAL else "link" if s<3140000 else
                     "both" if s>=3144000 else "narrow")
            yield group,s
    elif mode=="links":
        for s in (3141007,3141009,3141011,3141013):
            yield "narrow",s
    elif mode=="test":
        yield from cases()
        yield from assignments("regression")
    elif mode=="pilot":
        yield from development(mode)
    else:
        raise ValueError(mode)


def load(methods):
    info,models = {},{}
    if "F" in methods:
        models["act"] = read("act_100")[1]
        models["noise"] = torch.randn(900,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
        info["act"] = models["act"]["act"][2]["sha256"]
    if "H" in methods:
        source, = Path("/kaggle/input").rglob("segments.csv")
        models["history"] = train_context(source)
        models["goal"] = dict(np.load(source.with_name("goal.npz")))
        assert identity(models["history"])==CONTEXT
        info["history"] = CONTEXT
    if "G" in methods:
        file, = Path("/kaggle/input").rglob("local_bc.npz")
        models["model"] = dict(np.load(file))
        info["bc"] = hashlib.sha256(file.read_bytes()).hexdigest()
    return info,models


def snapshot(a):
    """Compact overlay for the physical decision frame. Raw depth remains on Kaggle."""
    out = {}
    for key,(packet,v) in a.scene.items():
        z,cam = packet[0]["top"]
        out[key+"_z"] = z.astype("f")
        out[key+"_mask"] = (v["arm"].astype("u1")+2*v["mask"].astype("u1")+
                            4*v["unexplained"].astype("u1")+8*v["removed"].astype("u1"))
        out[key+"_origin"] = cam.origin
        out[key+"_rotation"] = cam.rotation
        out[key+"_fov"] = cam.fovy
        for band in ("raw","kept"):
            out[key+"_"+band] = np.array([np.r_[xy,r,h] for xy,r,h in v[band]]).reshape(-1,5)
    return out


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    _,mode,methods = sys.argv[1:4]
    info,models = load(methods)
    rows,events,plans,reads = [],[],[],[]
    with rig() as args:
        t = args[0]
        if index==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=t.mj.__version__,
                python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                models=info,dt=t.m.opt.timestep,mode=mode,methods=methods),indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for g,s in list(assignments(mode))[index::3]:
                fixture = layout(g,s)
                for k in methods:
                    a = Task(args,s,k,models,camera)
                    row,ev = measure(a,fixture,g,k)
                    track = row["track"]
                    obs = [r for r in a.readings if r["state"]=="OBSERVE"]
                    row.update(scene=fingerprint(fixture),home_clear=int(obs[0]["top"]=="clear"),
                               seen=int(obs[-1]["why"]=="clear"),moves=len(a.looks),
                               arrivals=sum(x["arrived"] for x in a.looks),
                               learned=sum(r.get("applied",0) for r in a.records),**a.summary)
                    rows.append(row)
                    events.extend(ev)
                    plans.extend(dict(track=track,**r) for r in a.plans)
                    reads.extend(dict(track=track,**r) for r in a.readings)
                    if a.scene:
                        np.savez_compressed(h.OUT/(track+".depth"),**snapshot(a))
                h.write(f"progress{index}.csv",rows)
    return rows,events,plans,reads


def pack():
    paths = list(sorted(h.OUT.glob("*.npz")))
    with ZipFile(h.OUT/"replay.zip","w") as z,ZipFile(h.OUT/"full.zip","w") as raw:
        for path in paths:
            raw.write(path,path.name)
            if path.name.endswith(".depth.npz"):
                continue
            with np.load(path) as f:
                d = dict(f)
            u = d.pop("commands")
            ends = np.minimum(np.arange(0,len(u),20)+20,len(u))
            d["command"] = u[ends-1]
            for field in ("q","velocity","command","cube","sensor","others"):
                d[field] = d[field].astype("f")
            panel = path.with_suffix(".depth.npz")
            if panel.exists():
                with np.load(panel) as f:
                    # Keep measured depth within foreground and a decimated reference preview.
                    for field in f.files:
                        if field.endswith("_z"):
                            image = f[field]
                            d[field] = image[::3,::3].astype("f2")
                            d[field+"_pts"] = image[f[field[:-2]+"_mask"]>=2]
                        else:
                            d[field] = f[field]
            buf = BytesIO()
            np.savez_compressed(buf,**d)
            z.writestr(path.name,buf.getvalue())
    for name in ("full","replay"):
        with ZipFile(h.OUT/(name+".zip")) as z:
            assert z.testzip() is None
    for f in paths:
        move(f,Path("/kaggle/temp")/f.name)


if __name__=="__main__":
    names = ("trials","events","plans","readings")
    if sys.argv[2]=="study":
        import csv
        # No held-out rollout is drawn or used for algorithm selection.
        for group,kinds in (("links","CDE"),("pilot","ABCDEFGH")):
            sys.argv[2:4] = [group,kinds]
            parallel(worker,tuple(group+"_"+f for f in names))
        with (h.OUT/"pilot_trials.csv").open() as f:
            validation = list(csv.DictReader(f))
        assert len(validation)==18*8
        eligible = ""
        frozen = {}
        for k in "ABCDEFG":
            rows = [r for r in validation if r["policy"]==k]
            assert len(rows)==18
            complete = sum(int(r["complete"]) for r in rows)
            incidents = sum(any(int(r.get(f) or 0) for f in
                ("collision","wrong","unexpected","drop","recontact","recontacts")) for r in rows)
            incidents += sum("APPROACH" in r["states"].split("|") and not int(r["selected"]) for r in rows)
            eligible_base = k not in "FG" or "E" in eligible
            if complete and not incidents and eligible_base:
                eligible += k
            frozen[k] = dict(completed=complete,incidents=incidents)
        assert eligible, "no safe candidate"
        sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(Path(".").glob("phase09_payload*.py"))}
        freeze = dict(eligible=eligible,validation=frozen,sources=sources,seconds=30,
                      seeds=[s for _,s in cases()],models=load("FG")[0])
        (h.OUT/"freeze.json").write_text(json.dumps(freeze,indent=2))
        print("frozen",eligible,flush=True)
        sys.argv[2:4] = ["test",eligible]
    parallel(worker,names)
    pack()
