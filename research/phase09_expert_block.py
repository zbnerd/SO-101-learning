"""Size-bounded private output allocation using immutable, remotely reread receipts."""
from pathlib import Path
import json
from phase09_expert import wire, unique_split, filehash, verify
from phase09_expert_pack import pack, LIMIT


def inventory(block):
    root=Path(block)
    results={}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p!=root/"block.json":
            results[p.relative_to(root).as_posix()]=dict(bytes=p.stat().st_size,sha256=filehash(p))
    return results


def confirm(block,listing,manifest_hash):
    """Run on the read-only mount in the following session before granting next partition."""
    path=Path(block)/"block.json"
    if not path.is_file() or filehash(path)!=manifest_hash:
        raise ValueError("missing remote anchor")
    data=json.loads(path.read_bytes())
    actual=inventory(block)
    listing=list(listing)
    expected={f"{key}/{name}" for key in data["source"] for name in ("payload.zst","index.json")}
    if (not data["complete"] or not expected or set(actual)!=expected or len(listing)!=len(expected)+1
            or set(listing)!=expected|{"block.json"} or actual!=data["files"]):
        raise ValueError("remote mismatch")
    return data


def partition(inputs,output,prior=(),limit=LIMIT):
    """Single writer. inputs from catalog(), prior tuples from independent saved version metadata."""
    if not 0<limit<=LIMIT:
        raise ValueError("invalid block limit")
    done={}
    previous=None
    for anchor in prior:
        part=confirm(*anchor)
        if part["previous"]!=previous:
            raise ValueError("chain discontinuity")
        for k,sig in part["source"].items():
            if k in done:
                raise ValueError("episode repeated")
            done[k]=sig
        previous=anchor[2]
    unique_split([m for _,m in inputs.values()])
    for k,sig in done.items():
        if k not in inputs or filehash(inputs[k][0]/"manifest.json")!=sig:
            raise ValueError("source changed since first block")
    root=Path(output)
    if root.exists():
        raise FileExistsError(root)
    temp=root.with_name("."+root.name+".partial")
    temp.mkdir(parents=True)
    remaining=limit
    chosen={}
    for k,(path,m) in sorted(inputs.items()):
        if k in done:
            continue
        if k!=path.name or k!=m["id"] or m!=verify(path):
            raise ValueError("source changed after catalog")
        # Reserve space for file names and per-episode receipt. Refuse before publishing an overflow.
        estimate=2*int(m["raw"])+1_000_000
        if estimate>remaining:
            if not chosen:
                raise ValueError("single episode exceeds conservative budget")
            break
        used=pack(path,temp/k,remaining)
        chosen[k]=filehash(path/"manifest.json")
        remaining-=used+2048
    if not chosen:
        raise ValueError("no remaining episodes")
    index=temp/"block.json"
    index.write_bytes(wire(dict(previous=previous,source=chosen,files=inventory(temp),complete=True)))
    if sum(f.stat().st_size for f in temp.rglob("*") if f.is_file())>limit:
        raise ValueError("block overflow")
    temp.rename(root)
    return filehash(root/"block.json"),len(inputs)-len(done)-len(chosen)
