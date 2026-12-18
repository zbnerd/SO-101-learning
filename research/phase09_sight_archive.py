"""Verify selected Kaggle artifacts and preserve a self-contained 30 Hz replay."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import numpy as np

from phase09_range_archive import ROOT, digest, key, read, verify
from phase09_domain_report import write
from phase09_sight_protocol import assignments, METHODS, START, layout, shard

OUT = ROOT/"results/phase09-sight-v1"
FIG = ROOT/"figures/phase09/sight"


def example(tracks):
    def rank(key):
        g,s,m = key
        r = tracks[key]["meta"]
        base = tracks[g,s,"A"]["meta"]
        return (int(r["complete"]),not int(base["home_clear"]),not int(base["complete"]),
                int(r["strict_complete"]),int(r["physical"] or 0),int(r["verified"] or 0),
                len(set(r["states"].split("|"))),g in START,
                tracks[key]["readings"][0]["top"]=="occluded",m=="B",int(r["steps"]),-s)
    active = [k for k,t in tracks.items() if int(t["meta"]["arrivals"]) and
              not int(t["meta"]["home_clear"]) and int(t["meta"]["seen"])]
    return max(active or tracks,key=rank)


def validate(rows):
    expected = {(g,s,k) for g,s in assignments() for k in METHODS}
    lookup = {key(r):r for r in rows}
    if set(lookup)!=expected or len(rows)!=len(expected):
        raise ValueError("Missing or duplicate controller assignment")
    for g,s in assignments():
        batch = [lookup[g,s,m] for m in METHODS]
        if len({r["initial"] for r in batch})!=1 or len({r["home_clear"] for r in batch})!=1:
            raise ValueError("Inconsistent initial physics or first detection")
        fixture = layout(g,s)
        for r in batch:
            assert r["shape"]==fixture.shape and int(r["draws"])==fixture.attempts
            np.testing.assert_allclose([float(r[k]) for k in
                ("cube_x","cube_y","cube_yaw","dest_x","dest_y","dest_yaw")],
                (*fixture.cube,*fixture.dest),atol=1e-12)
            if r["policy"] in "AC":
                assert int(r["moves"])==0
            assert int(r["arrivals"])<=int(r["moves"])<=2
            assert int(r["steps"]) <= (36000 if g=="long" else 18000)
    return lookup


def notebook(raw,result):
    def source(path):
        meta = json.loads((path/"kernel-metadata.json").read_text())
        nb = json.loads((path/meta["code_file"]).read_text())
        return meta,["".join(c["source"]).strip() for c in nb["cells"]]
    m,cells = source(raw)
    saved,back = source(raw.with_name(raw.name+"src"))
    assert cells==back
    for k in ("id","enable_internet","enable_gpu","enable_tpu","is_private"):
        assert m[k]==saved[k]
    assert sorted(m["kernel_sources"])==sorted(saved["kernel_sources"])
    assert m["is_private"] and not any(m[k] for k in ("enable_gpu","enable_tpu","enable_internet"))
    files = {f.name:digest(f.read_bytes()) for f in sorted(result.iterdir())
             if f.name in ("trials.csv","events.csv","looks.csv","readings.csv","plans.csv",
                           "matrix.csv","runtime.json","replay.zip","zones.csv")}
    return dict(id=m["id"],private=True,device="cpu",inputs=m["kernel_sources"],
                docker_image=saved.get("docker_image"),
                stripped_cells_sha256=digest(json.dumps(cells).encode()),outputs=files,
                runtime=json.loads((result/"runtime.json").read_text()))


def pack(root,manifest):
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    runs,archives,combined = {},{},defaultdict(list)
    for name,entry in sorted(manifest.items()):
        folder,version = entry
        src = root/(folder+"out")
        run = notebook(root/folder,src)
        runs[name] = dict(run,version=version)
        if name=="test" and "full.zip" not in (src/"files.txt").read_text():
            raise ValueError("600 Hz archive missing")
        rows = read(src/"trials.csv")
        if name.startswith("dev"):
            for f in run["outputs"]:
                if f.endswith(".csv"):
                    write(OUT,name+"_"+f,read(src/f))
            if name!="dev3":
                continue
            rows = [r for r in rows if r["group"]=="link"]
            assert set(map(key,rows))=={("link",s,m) for s in (3131016,3131018) for m in METHODS}
            chunks = [list(map(key,rows))]
        elif name=="test":
            assert set(map(key,rows))=={x for i in (1,2,3) for x in shard(i)}
            chunks = [list(shard(i)) for i in (1,2,3)]
        else:
            assert set(map(key,rows))==set(shard(int(name[-1])))
            chunks = [list(shard(int(name[-1])))]
        for f in ("events","looks","readings","plans","zones"):
            if name!="dev3" and (src/(f+".csv")).exists():
                combined[f].extend(read(src/(f+".csv")))
        shard_ids = [next(shard(i)) for i in (1,2,3)]
        for keys in chunks:
            selected = set(keys)
            archive = "link.zip" if name=="dev3" else "test"+str(1+list(shard_ids).index(keys[0]))+".zip"
            with ZipFile(src/"replay.zip") as raw, ZipFile(FIG/archive,"w") as z:
                for r in rows:
                    if key(r) not in selected:
                        continue
                    g,s,m = key(r)
                    entry = r["track"]+".npz"
                    data = raw.read(entry)
                    with np.load(BytesIO(data),allow_pickle=False) as f:
                        d = dict(f)
                    r.update(safe_stop=int(r["stop"]=="SAFE_STOP"),archive="",replay_sha="")
                    if g!="long":
                        verify(r,d)
                        z.writestr(ZipInfo(entry),data)
                        r.update(archive=archive,replay_sha=digest(data))
                    r["home_pose"] = int(len(d["audit"])>=15 and d["audit"][-15:,3].all()
                                         and "RETURN_HOME" in r["states"])
                    if g=="long":
                        prior = next(x for x in combined["trials"] if x["group"]=="old" and key(x)[1:]==(s,m))
                        with ZipFile(FIG/prior["archive"]) as prev, np.load(BytesIO(
                                prev.read(prior["track"]+".npz"))) as official:
                            for field in ("q","cube","command","sensor"):
                                np.testing.assert_array_equal(official[field],d[field][:len(official[field])])
                        r["prefix_matched"] = 1
                    combined["development" if name=="dev3" else "trials"].append(r)
            archives[archive] = digest((FIG/archive).read_bytes())
    if "trials" in combined:
        validate(combined["trials"])
    for name,table in combined.items():
        write(OUT,name+".csv",sorted(table,key=lambda r:r["track"]))
    (OUT/"runs.json").write_text(json.dumps(dict(base="65c189b",runs=runs,archives=archives),indent=2)+"\n")


def load(development=False):
    runs = json.loads((OUT/"runs.json").read_text())
    rows = read(OUT/"development.csv")
    if not development:
        official = read(OUT/"trials.csv")
        validate(official)
        rows += official
    obs = defaultdict(list)
    for r in read(OUT/"dev3_readings.csv")+([] if development else read(OUT/"readings.csv")):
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
                    raise ValueError("Mismatched recording")
                with np.load(BytesIO(data),allow_pickle=False) as f:
                    d = dict(f)
                verify(r,d)
                readings = obs[r["track"]]
                assert readings and float(readings[0]["stamp"])==0
                assert all(float(i["stamp"])<=float(j["stamp"]) for i,j in zip(readings,readings[1:]))
                assert len(readings[0]["silhouettes"])==48*64
                assert int(r["home_clear"])==int(readings[0]["top"]=="clear")
                assert int(r["seen"])==int([i for i in readings if i["state"]=="OBSERVE"][-1]["why"]=="clear")
                tracks[key(r)] = dict(**d,meta=r,readings=readings)
    assert len(tracks)==(10 if development else 635)
    return tracks


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("manifest",type=Path)
    args = cli.parse_args()
    pack(args.root,json.loads(args.manifest.read_text()))
    print(example(load()))
