"""Read-only check of the pre-study result corpus, including non-standard column names."""
from collections import defaultdict
from hashlib import sha1, sha256
from pathlib import Path
import re
import subprocess
from phase10_loop_cpu import ROOT, BASE, FINAL, DEV, OUT, load, digest, save
from phase09_gates_cpu import write


def scenes(path):
    return [x for part in load(path)["jobs"].values() for x in part]


def check():
    final,dev=scenes(FINAL),scenes(DEV)
    seeds={str(x["seed"]).encode() for x in final}
    layouts={x["scene"].encode() for x in final}
    assert len(layouts)==len(seeds)==len(final)==120
    assert not any(str(x["seed"]).encode() in seeds or x["scene"].encode() in layouts for x in dev)
    assert digest(DEV)==load(FINAL)["development"]
    # Check all seed-like integers, even in track keys, and every stored 64-hex fingerprint.
    seed=re.compile(rb"(?<![a-zA-Z0-9.])452[1-4]0[0-2][0-9](?![a-zA-Z0-9])")
    scene=re.compile(rb"[a-f0-9]{64}")
    baseline=subprocess.check_output(["git","ls-tree","-r",BASE,"--","results/"],cwd=ROOT)
    groups=defaultdict(list)
    for entry in baseline.decode().splitlines():
        meta,name=entry.split("\t",1)
        path=Path(name)
        if not name.startswith(("results/phase09","results/phase10")) or path.suffix not in (".csv",".json",".jsonl"):
            continue
        data=(ROOT/path).read_bytes()
        header=f"blob {len(data)}\0".encode()
        if sha1(header+data).hexdigest()!=meta.split()[2]:
            data=subprocess.check_output(["git","show",f"{BASE}:{name}"],cwd=ROOT)
        ids=set(seed.findall(data)) & seeds
        common=set(scene.findall(data)) & layouts
        if ids or common:
            raise ValueError((name,ids,common))
        groups[path.parts[1]].append((name,meta.split()[2]))
    assert "phase10-rpl-v1" in groups and "phase09-redesign-v1" in groups
    rows=[dict(run=k,files=len(files),seed_collisions=0,scene_collisions=0,
               list_sha256=sha256(repr(files).encode()).hexdigest()) for k,files in groups.items()]
    write(OUT/"exclusions.csv",rows)
    save(OUT/"exclusions.json",dict(base=BASE,allocation=digest(FINAL),development=len(dev),independent=len(final),
         datasets=len(rows),files=sum(x["files"] for x in rows),seed_collisions=0,scene_collisions=0))
    print(load(OUT/"exclusions.json"))


if __name__=="__main__":
    check()
