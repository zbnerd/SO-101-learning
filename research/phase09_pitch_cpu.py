"""Generate immutable private CPU notebooks, never submit from here."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from phase09_gates_cpu import OUT as OLD, ROOT,R,notebook,read,save,write
from phase09_gates_protocol import fresh
from phase09_pair_collect import digest,load,risk

OUT=ROOT/"results/phase09-pitch-v1"
BASE="8c5070749abc53d1f7311aea148a1f626d84c196"
FILES="reflex_sense reflex_control reflex_noise reflex_roll gates_entry gates_control gates_probe gates_ledger gates_chain gates_tilts gates_shadow gates_controls expert expert_pack expert_storage pitch_math pitch_search".split()


def hashes():
    return {p.name:digest(p) for p in sorted(R.glob("phase09_*.py"))
            if not p.name.startswith("phase09_pitch") or p.stem[8:] in (*FILES,"pitch_roll")}


def allocation(job):
    path=OUT/("development.json" if job=="development" else "freeze.json")
    if not path.exists():
        if job!="development":
            raise ValueError("Require eligibility review before freezing")
        new=[dict(x,split="validation") for x in fresh(3981000,2)]
        before=[dict(seed=int(r["seed"]),group=r["group"],scene=r["scene"],split="regression",arms=list("CPL"))
                for r in read(OLD/"seeds.csv") if r["reason"]=="approach_ik" or r["seed"]=="3802026"]
        assert len(before)==6
        save(path,dict(labels=list("ABCDEFGHPL"),jobs={job:new+before},sources=hashes(),base=BASE,
            rule=dict(min_complete=1,risk=0,unsafe_approval=0,
                      interaction=["A","C","G","H"],controls={"old":"ABCD EFPL".replace(" ",""),"new":"GH"},
                      timing=[600,30,30],split="never train",budget=[5,2,7])))
    data=load(path)
    assert data["sources"]==hashes() and job in data["jobs"]
    return path


def create(base,folder,job):
    files=[R/("phase09_"+k+".py") for k in FILES]
    folder.mkdir(parents=True,exist_ok=True)
    temp=folder.parent/"allocation.json"
    temp.write_bytes(allocation(job).read_bytes())
    config=folder.parent/"records.json"
    save(config,dict(commit=BASE,source={"allocation.json":digest(temp)},environment=load(OLD/"records.json")["environment"]))
    program="phase09_pitch_roll"
    notebook(base,folder,job,program,[*files,temp,config])
    rename(folder,job)


def rename(folder,job):
    path=folder/"kernel-metadata.json"
    meta=load(path)
    old=folder/meta["code_file"]
    book=load(old)
    # Keep the allocation digest identical inside the notebook and on GitHub.
    import base64,zlib
    for cell in book["cells"]:
        src=cell["source"]
        if src.startswith("%%writefile") and src.splitlines()[0].endswith(".json"):
            name=Path(src.splitlines()[0]).name
            data=src.split("\n",1)[1].encode()
            payload=base64.b64encode(zlib.compress(data,9)).decode()
            cell["source"]=(f"import base64, zlib, hashlib\nblob=zlib.decompress(base64.b64decode({payload!r}))\n"
                f"assert hashlib.sha256(blob).hexdigest()=={sha256(data).hexdigest()!r}\n(work/{name!r}).write_bytes(blob)")
    slug="so101-pitch-"+job
    meta.update(id="geekdele/"+slug,title="SO101 Pitch "+job.title(),code_file=slug+".ipynb")
    book["cells"][0]["source"]="# 9v·9w "+job+"\n학습 없이 접근 및 인양 각도, 인식 융합과 계획을 비교한다. 센서 제어와 사후 채점을 분리한다."
    (folder/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    save(path,meta)
    old.unlink()


if __name__=="__main__":
    create(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
