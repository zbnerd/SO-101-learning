"""Size-bounded private output allocation using immutable, remotely reread receipts."""
from pathlib import Path
import json
from tempfile import mkdtemp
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
    root.parent.mkdir(parents=True,exist_ok=True)
    # Preserve evidence from an interrupted write without reusing a partial directory.
    temp=Path(mkdtemp(prefix="."+root.name+"-",suffix=".partial",dir=root.parent))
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


def receipt(mount,files,anchor):
    """Use the independent versioned remote file list, relative to the saved block."""
    rows=Path(files).read_text().splitlines()
    if not rows or not all(row and row==row.strip() for row in rows):
        raise ValueError("empty or malformed remote listing")
    return Path(mount),rows,anchor


def main(argv=None):
    """One CPU notebook output per invocation. No data or account network access."""
    import argparse
    from phase09_expert_convert import catalog
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("archives",type=Path,nargs="+")
    parser.add_argument("--blocked",type=Path,required=True,help="JSON list of protected seeds and fingerprints")
    parser.add_argument("--previous",action="append",nargs=3,metavar=("MOUNT","LISTING","SHA256"),default=[])
    parser.add_argument("--limit",type=int,default=LIMIT)
    args=parser.parse_args(argv)
    blocked=json.loads(args.blocked.read_bytes())
    if not isinstance(blocked,list) or not blocked or any(type(x) not in (int,str) for x in blocked):
        raise ValueError("expected nonempty protected ID list")
    blocked={int(x) if isinstance(x,str) and x.isdigit() and len(x)<16 else x for x in blocked}
    inputs=catalog(args.archives,blocked)
    for _,meta in inputs.values():
        if meta["split"] in ("train","validation","test") and (
            meta.get("oracle") or any(meta.get(k) in blocked for k in ("seed","scene","lineage","placement","trajectory"))
        ):
            raise ValueError("protected data in a learning partition")
    anchors=[receipt(*entry) for entry in args.previous]
    stamp,remaining=partition(inputs,args.destination,anchors,args.limit)
    print(json.dumps(dict(block=args.destination.name,sha256=stamp,remaining=remaining,
                          bytes=sum(p.stat().st_size for p in args.destination.rglob("*") if p.is_file()))))


if __name__=="__main__":
    main()
