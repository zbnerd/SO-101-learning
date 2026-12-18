"""Verify private CPU versions and prepare the portable subset of their artifacts."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZipInfo
import numpy as np

from phase09_range_archive import ROOT,digest,key,read,verify
from phase09_sight_archive import notebook,write
from phase09_payload_protocol import cases,development,fingerprint,layout,EXTRA,HISTORICAL

OUT = ROOT/"results/phase09-payload-v1"
FIG = ROOT/"figures/phase09/payload"
FILES = dict(pixels="trials views parts",link="trials options witness",expert="experts",
             guard="trials controls",safety="trials controls",ridge="features selection errors")
FINAL = "trials events plans readings"
INTEGRATED = "integrated"


def fileinfo(root,job,files):
    base = root/(job if job==INTEGRATED else "payload-"+job)
    src = root/(base.name+"out")
    info = notebook(base,src)
    info["version"] = 2 if job==INTEGRATED else 1
    listing = (src/"files.txt").read_text()
    for name in files:
        if name not in listing:
            raise ValueError(name)
        info["outputs"][name] = digest((src/name).read_bytes())
    return info,src


def diagnostics(root):
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    runs = {}
    for job,names in FILES.items():
        files = [name+".csv" for name in names.split()]
        runs[job],src = fileinfo(root,job,files)
        for f in files:
            (OUT/(job+"_"+f)).write_bytes((src/f).read_bytes())
    (OUT/"sources.json").write_text(json.dumps(runs,indent=2)+"\n")


def unpack(data):
    with np.load(BytesIO(data),allow_pickle=False) as f:
        return dict(f)


def check_freeze(pilot,freeze):
    """Recompute admission using the pilot only, never the independent results."""
    assigned = {(g,s,k) for g,s in development("pilot") for k in "ABCDEFGH"}
    assert {key(r) for r in pilot}==assigned and len(pilot)==len(assigned)
    assert freeze["seconds"]==30 and freeze["seeds"]==[s for _,s in cases()]
    eligible = ""
    for k in "ABCDEFG":
        rows = [r for r in pilot if r["policy"]==k]
        incidents = sum(any(int(r[f] or 0) for f in
            ("wrong","collision","unexpected","recontacts","recontact","drop")) for r in rows)
        incidents += sum("APPROACH" in r["states"].split("|") and not int(r["selected"]) for r in rows)
        n = sum(int(r["complete"]) for r in rows)
        assert freeze["validation"][k]=={"completed":n,"incidents":incidents}
        if n and not incidents and (k not in "FG" or "E" in eligible):
            eligible += k
    assert eligible and eligible==freeze["eligible"]


def validate(rows,methods):
    expected = set(cases())
    lookup = {key(r):r for r in rows}
    assert len(lookup)==len(rows)==130*len(methods)
    for group,s in expected:
        scene = layout(group,s)
        for k in methods:
            r = lookup[group,s,k]
            assert fingerprint(scene)==r["scene"] and scene.shape==r["shape"]
            np.testing.assert_allclose([float(r[n]) for n in
                ("cube_x","cube_y","cube_yaw","dest_x","dest_y","dest_yaw")],
                [*scene.cube,*scene.dest],atol=1e-12)
    assert {s for g,s,k in lookup if (g,s) not in expected}==set(EXTRA)|set(HISTORICAL)
    for seed in {s for _,s,_ in lookup}:
        group = [r for r in rows if int(r["seed"])==seed]
        assert len({r["initial"] for r in group})==len({r["scene"] for r in group})==1
        assert all(r["initial"] and r["scene"] for r in group)
        assert {r["policy"] for r in group}==set(methods)
        for stage,variants in (("lower","EFG"),("close","EF")):
            sub = [r for r in group if r["policy"] in variants]
            for field in ("state","prefix"):
                assert len({r.get(stage+"_"+field,"") for r in sub})<=1
    train = {r["scene"] for r in read(OUT/"expert_experts.csv")}
    pilot = {r["scene"] for r in read(OUT/"pilot_trials.csv")}
    assert len(train)==144 and len(pilot)==18 and train.isdisjoint(pilot)
    assert (train | pilot).isdisjoint(r["scene"] for r in rows)


def pack(root):
    files = [s+f+".csv" for s in ("","links_","pilot_") for f in FINAL.split()]
    run,src = fileinfo(root,INTEGRATED,files+["freeze.json","replay.zip"])
    assert "full.zip" in (src/"files.txt").read_text()
    freeze = json.loads((src/"freeze.json").read_text())
    check_freeze(read(src/"pilot_trials.csv"),freeze)
    for n,v in freeze["sources"].items():
        assert digest((ROOT/"research"/n).read_bytes())==v,n
    rows = read(src/"trials.csv")
    for f in files:
        if f!="trials.csv":
            (OUT/f).write_bytes((src/f).read_bytes())
    validate(rows,freeze["eligible"])
    archives = {}
    with ZipFile(src/"replay.zip") as raw:
        assert raw.testzip() is None
        for part in range(8):
            path = FIG/f"tracks{part}.zip"
            with ZipFile(path,"w") as z:
                for r in rows[part::8]:
                    f = r["track"]+".npz"
                    data = raw.read(f)
                    d = unpack(data)
                    verify(r,d)
                    r.update(archive=path.name,replay_sha=digest(data))
                    z.writestr(ZipInfo(f),data)
            archives[path.name] = digest(path.read_bytes())
    write(OUT,"trials.csv",rows)
    (OUT/"runs.json").write_text(json.dumps(dict(run=run,freeze=freeze,archives=archives),indent=2)+"\n")


def load():
    runs = json.loads((OUT/"runs.json").read_text())
    check_freeze(read(OUT/"pilot_trials.csv"),runs["freeze"])
    rows = read(OUT/"trials.csv")
    validate(rows,runs["freeze"]["eligible"])
    obs = defaultdict(list)
    for r in read(OUT/"readings.csv"):
        obs[r["track"]].append(r)
    tracks = {}
    for name,sha in runs["archives"].items():
        path = FIG/name
        if digest(path.read_bytes())!=sha:
            raise ValueError(name)
        with ZipFile(path) as z:
            for r in rows:
                if r["archive"]!=name:
                    continue
                data = z.read(r["track"]+".npz")
                if digest(data)!=r["replay_sha"]:
                    raise ValueError(r["track"])
                d = unpack(data)
                verify(r,d)
                recordings = obs[r["track"]]
                assert recordings and float(recordings[0]["stamp"])==0
                tracks[key(r)] = dict(**d,meta=r,readings=recordings)
    assert len(tracks)==len(rows)
    return tracks


if __name__=="__main__":
    root = Path(sys.argv[1])
    diagnostics(root)
    if "--diagnostics" not in sys.argv:
        pack(root)
