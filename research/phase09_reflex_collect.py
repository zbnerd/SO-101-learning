"""Check private saved sources and all compact physical traces. Raw RGB stays on Kaggle."""
from collections import defaultdict
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile

import numpy as np

from phase09_pair_collect import source,digest,dump,write,read,verify,paired,load
from phase09_reflex_cpu import FIG,OUT,PAIR
from phase09_reflex_control import statistics


def receipt(base,job,folder):
    cfg,cells=source(base/job)
    saved,remote=source(base/(job+"src"))
    assert cfg["id"]==saved["id"]=="geekdele/so101-reflex-"+job and cells==remote
    assert all(m["is_private"] and not any(m[k] for k in ("enable_gpu","enable_tpu","enable_internet"))
               for m in (cfg,saved))
    assert sorted("/".join(s.split("/")[:2]) for s in cfg["kernel_sources"])==sorted(saved["kernel_sources"])
    assert cfg["dataset_sources"]==saved["dataset_sources"]
    listed=(folder/"files.txt").read_text().splitlines()
    required={"joints":["params.json","joint.csv","runs.csv"],"seeds":["noise.csv","variation.csv"],
              "plant":["physics.csv"]}.get(job,["trials.csv","sensors.csv","decisions.csv","replay.zip","full.zip"])
    assert set(required)<=set(listed)
    assert all((folder/f).exists() for f in required if f!="full.zip")
    return dict(kernel=cfg["id"],version=1,inputs=cfg["kernel_sources"],datasets=cfg["dataset_sources"],
                private=True,gpu=False,docker=saved.get("docker_image"),files=listed,
                cells=sha256(json.dumps(cells).encode()).hexdigest(),
                sources={s.splitlines()[0].split("/")[-1]:sha256(s.split("\n",1)[1].strip().encode()).hexdigest()
                         for s in cells if s.startswith("%%writefile") and "phase09_reflex" in s.splitlines()[0]},
                outputs={f.name:digest(f) for f in sorted(folder.iterdir()) if f.suffix in (".zip",".csv",".json")})


def index(rows):
    answer=defaultdict(list)
    for r in rows:
        answer[r["track"]].append(r)
    return answer


def trace(r,d,actions,samples):
    verify(r,d)
    n=int(r["steps"])
    if not r["preclose"]:
        assert not actions and not samples
        return
    start=int(r["close_step"])
    assert len(samples)==min(n-start,1000)
    x=np.array([[float(a[k]) for k in ("step","left","right","load","angle","target")]
                for a in samples])
    assert np.isfinite(x).all()
    if not len(x):
        return
    np.testing.assert_array_equal(x[:,0],start+np.arange(1,len(x)+1))
    summary=statistics(x.tolist())
    for k,v in summary.items():
        if k in r and v is not None:
            np.testing.assert_allclose(v,float(r[k]))
        r[k]=v
    end=np.minimum(np.arange(20,len(x)+20,20),len(x))-1
    frames=start//20+np.arange(len(end))
    np.testing.assert_allclose(x[end,5],d["command"][frames,5],atol=1e-6)
    np.testing.assert_allclose(x[end,1:4],d["sensor"][frames],atol=1e-6)
    if r["policy"]!="fsm":
        assert len(end)<=len(actions)<=len(end)+1
        for j,a in enumerate(actions):
            assert int(a["frame"])==start//20+j
            if j<len(end):
                assert a["decision"]=="clear" and float(a["jaw_cmd"])==x[end[j],5]
                if "filtered" in a:
                    assert float(a["filtered"])==float(a["jaw_cmd"])
        applied=actions[:len(end)]
        r.update(decisions=len(applied),interventions=sum(int(a.get("intervention",0)) for a in applied))
        if "inference_ms" in actions[0]:
            for k in ("inference_ms","control_ms"):
                r[k]=np.mean([float(a[k]) for a in applied])
    u=d["command"][frames].astype(float)
    r["tracking_rad"]=np.mean((x[end,5]-x[end,4])**2)**.5
    r["reopening"]=int(sum((np.diff(u[:,5])>.001)&(np.minimum.accumulate(np.diff(u[:,5]))<-.001)))
    r["peak_frame"]=int(frames[u[:,5].argmax()])
    for order,name in enumerate(("speed","accel","jerk"),1):
        if len(u)>order:
            for joint,v in enumerate(abs(np.diff(u,order,axis=0)*30**order).max(0)):
                r[f"{name}{joint}"]=v


def collect(base,job):
    folder=base/(job+"out")
    info=receipt(base,job,folder)
    out=OUT/job
    out.mkdir(parents=True,exist_ok=True)
    if job in ("joints","seeds","plant"):
        for f in info["outputs"]:
            copyfile(folder/f,out/f)
    else:
        rows=read(folder/"trials.csv")
        original={r["track"]:r for r in read(PAIR/"dev/trials.csv")}
        src=load(PAIR/"protocol.json")
        act=read(folder/"decisions.csv")
        actions=index(act)
        sensors=index(read(folder/"sensors.csv"))
        if job=="contact":
            labels=[k for k in src["controllers"] if k=="fsm" or k.endswith(("real4367_jaw","real34_jaw"))]
            assert len(rows)==42
            jobs=src["dev"]
            for r in rows:
                old=original[r["track"]]
                assert all(old[k]==r[k] for k in ("sha256","reason","steps","strict_complete","preclose"))
                r.update(scene=old["scene"],scope=old["scope"])
            oldact=index(read(PAIR/"dev/decisions.csv"))
            assert all(a==oldact[k] for k,a in actions.items())
        else:
            runtime=load(folder/"runtime.json")
            jobs,labels=runtime["jobs"],runtime["controllers"]
            info["runtime"]=runtime
            if (out/"study.json").exists():
                src=load(out/"study.json")
                assert jobs==src["jobs"][job] and labels==src["labels"]
            else:
                assert jobs==src["dev"]
        paired(rows,jobs,labels)
        with ZipFile(folder/"replay.zip") as z:
            assert len(z.namelist())==len(rows)
            for r in rows:
                track=r["track"]
                assert r["scene"]==src["scenes"][r["seed"]]
                other=original.get("narrow_"+r["seed"]+"_fsm")
                if other:
                    assert r["preclose"]==other["preclose"] and r["initial"]==other["initial"]
                with np.load(BytesIO(z.read(track+".npz")),allow_pickle=False) as npz:
                    trace(r,dict(npz),actions[track],sensors[track])
        (FIG/job).mkdir(parents=True,exist_ok=True)
        copyfile(folder/"replay.zip",FIG/job/"replay.zip")
        if job in ("contact","slow"):
            # Keep the displayed development example at native sensor frequency.
            keys={"bc_real4367_jaw","act_real4367_jaw","bc_A3","act_A3"}
            write(out/"example.csv",[v for r in rows if r["seed"]=="3700003" and r["policy"] in keys
                                     for v in sensors[r["track"]]])
        if job.startswith("final-"):
            events=read(folder/"events.csv")
            terminal={k:v[-1] for k,v in index(events).items()}
            for r in rows:
                end=terminal[r["track"]]
                assert end["state"]==r["stop"]
                assert abs(float(end["sim_s"])-float(r["duration"]))<1e-5
            write(out/"events.csv",events)
        write(out/"trials.csv",rows)
        write(out/"decisions.csv",act)
        print(job,len(rows),len(act),len(sensors))
    dump(out/"run.json",info)


if __name__=="__main__":
    for item in sys.argv[2:]:
        collect(Path(sys.argv[1]),item)
