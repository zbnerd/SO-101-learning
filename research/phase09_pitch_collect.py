"""Reconcile local allocations, saved Kaggle sources, remote inventories and reduced playbacks."""
from pathlib import Path
from hashlib import sha256
from shutil import copyfile
from zipfile import ZipFile
from io import BytesIO
import sys
import json
import numpy as np
from phase09_pitch_cpu import OUT,ROOT,digest,save,read,load
from phase09_adapt_archive import source
from phase09_range_archive import verify

FIG=ROOT/"figures/phase09/pitch"


def allocation(job):
    if job.startswith("x-"):
        name="shadow" if job=="x-shapes" else "development" if job=="x-dev" else "freeze"
        return ROOT/"results/phase09-fusion-v1"/(name+".json")
    return OUT/("development.json" if job=="development" else "freeze.json")


def check(rows,receipts,files,job):
    spec=load(allocation(job))
    expected={(int(s["seed"]),key):s for s in spec["jobs"][job] for key in s.get("arms",spec["labels"])}
    by_track={r["track"]:r for r in receipts}
    assert len(by_track)==len(receipts)==len(rows)==len(expected)
    initial={}
    for r in rows:
        seed=int(r["seed"])
        item=expected.pop((seed,r["policy"]))
        assert (r["group"],r["scene"],r["split"])==(item["group"],item["scene"],item.get("split","test"))
        assert initial.setdefault(seed,r["initial"])==r["initial"]
        receipt=by_track.pop(r["track"])
        assert int(r["steps"])==int(receipt["samples"]) and (int(r["steps"])+19)//20+1==int(receipt["states"])
        assert int(receipt["size"])>0 and all(len(receipt[k])==64 for k in ("manifest","payload","index"))
        assert receipt["path"]==f'blocks/{job}-{seed}-{r["policy"]}'
        for k in ("index.json","payload.zst"):
            assert receipt["path"]+"/"+k in files
    assert not expected and not by_track and len(set(initial.values()))==len(initial)


def audit_proof(root,raw):
    """Match every remote verification to a unique, previously collected attempt."""
    plan=load(root/"freeze.json")
    rows={r["track"]:r for name in plan["jobs"] for r in read(root/name/"trials.csv")}
    bills={r["track"]:r for name in plan["jobs"] for r in read(root/name/"receipts.csv")}
    assert len(rows)==len(bills)==120*len(plan["labels"])
    verified=read(raw/"audit.csv")
    assert len(verified)==len(rows)
    restored={x["seed"] for x in rows.values() if int(x["complete"])}
    for checkrow in verified:
        key=checkrow["track"]
        x=rows.pop(key)
        b=bills[key]
        assert int(checkrow["common"])==(x["seed"] not in restored)
        assert checkrow["verified"]==checkrow["replay_checked"]=="1"
        assert checkrow["bytes"]==b["size"] and checkrow["packets"]==b["packets"]
        assert checkrow["physics"]==x["steps"] and int(checkrow["commands"])+1==int(b["states"])
        assert np.isfinite(float(checkrow["bin_mm"]))
    assert not rows
    assert {x["track"] for x in read(raw/"detections.csv")}<=set(bills)
    if root==OUT:
        missed={x["seed"] for part in plan["jobs"].values() for x in part}-set(map(int,restored))
        expected={(k,mode) for k in missed for mode in ("zero","starts","angles","symmetry")}
        for x in read(raw/"endpoints.csv"):
            expected.remove((int(x["seed"]),x["mode"]))
            assert not int(x["dispatch"])
        assert not expected


def collect(folder,job,version=1):
    raw=folder/(job+"out")
    meta,cells=source(folder/job)
    live,saved=source(folder/(job+"src"))
    assert cells==saved and meta["id"]==live["id"]=="geekdele/so101-pitch-"+job
    for x in (meta,live):
        assert x["is_private"] and not any(x[k] for k in ("enable_internet","enable_gpu","enable_tpu"))
    assert sorted(x.split("/")[1] for x in meta["kernel_sources"])==sorted(x.split("/")[1] for x in live["kernel_sources"])
    files=set((raw/"files.txt").read_text().splitlines())
    assert "runtime.json" in files
    target=allocation(job).parent/job
    if job in ("review","x-audit"):
        env=load(raw/"runtime.json")
        assert env["job"]==job and env["allocation"]==digest(allocation(job))
        audit_proof(target.parent,raw)
    chart=FIG.parent/"fusion" if job.startswith("x-") else FIG
    play=chart/job/"replay.zip"
    if job.startswith("x-"):
        assert load(raw/"runtime.json")["allocation"]==digest(allocation(job))
        if job in ("x-shapes","x-multi"):
            plan=load(allocation(job))
            expected={(int(seed),int(level),k) for seed,level in plan["scenes"] for k in [*plan["geometry"],"Oracle"]}
            queries=read(raw/"planning.csv")
            assert len(queries)==len(expected)==1320
            for q in queries:
                expected.remove((int(q["seed"]),int(q["level"]),q["method"]))
                assert q["issued"]=="0" and f'expert/{job}-{q["seed"]}-query/manifest.json' in files
            assert len(set(q["scene"] for q in queries))==110
            if job=="x-multi":
                prior=read(target.parent/"x-shapes/planning.csv")
                assert not {r["scene"] for r in prior}.intersection({r["scene"] for r in queries})

    if "trials.csv" in files:
        rows=read(raw/"trials.csv")
        check(rows,read(raw/"receipts.csv"),files,job)
        assert load(raw/"runtime.json")["allocation"]==digest(allocation(job))
        with ZipFile(raw/"replay.zip") as bundle:
            assert bundle.testzip() is None and len(bundle.namelist())==len(rows)
            for r in rows:
                with np.load(BytesIO(bundle.read(r["track"]+".npz"))) as d:
                    verify(r,d)
        play.parent.mkdir(parents=True,exist_ok=True)
        copyfile(raw/"replay.zip",play)
    target.mkdir(parents=True,exist_ok=True)
    checks={}
    for p in sorted(raw.iterdir()):
        if p.name not in files or p.name.startswith("progress") or p.suffix not in (".csv",".json",".zip"):
            continue
        checks[p.name]=digest(p)
        if p.suffix!=".zip":
            copyfile(p,target/p.name)
    save(target/"run.json",dict(id=meta["id"],version=version,inputs=meta["kernel_sources"],
        private=True,gpu=False,source=sha256(json.dumps(cells).encode()).hexdigest(),
        image=live.get("docker_image"),remote=sorted(files),sha256=checks))
    print(job,len(files),"remote files",len(checks),"retrieved metrics")


if __name__=="__main__":
    collect(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 1)
