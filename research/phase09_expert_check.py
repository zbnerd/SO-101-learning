"""Match every remotely listed private path against a hashed, small manifest copy."""
import sys
import json
from pathlib import Path
from phase09_gates_cpu import OUT,read,save
from phase09_expert import filehash,unique_split


def validate(root,job):
    files=set((root/(job+"out")/"files.txt").read_text().splitlines())
    rows=read(OUT/job/"sizes.csv")
    docs=[]
    seen=set()
    for x in rows:
        directory="expert/"+x["id"]+"/"
        path=directory+"manifest.json"
        f=root/(job+"index")/path
        if not f.is_file():
            f=root/(job+"out")/path
        assert filehash(f)==x["sha"] and path in files
        m=json.loads(f.read_bytes())
        assert m["complete"] and m["id"]==x["id"]
        for name in m["files"]:
            assert directory+name in files
            seen.add(directory+name)
        assert int(x["size"])==sum(y["bytes"] for y in m["files"].values())
        seen.add(path)
        docs.append({k:v for k,v in m.items() if k!="files"})
    unique_split(docs)
    assert seen=={f for f in files if f.startswith("expert/")}
    save(OUT/job/"inventory.json",dict(episodes=docs,paths=len(seen),
         bytes=sum(int(x["size"]) for x in rows),verification="private SHA-256 reread plus downloaded manifest hashes and remote names"))
    print(job,len(rows),len(seen),sum(int(x["size"]) for x in rows))


if __name__=="__main__":
    validate(Path(sys.argv[1]),sys.argv[2])
