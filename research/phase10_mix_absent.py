"""Controlled destination removal in the original randomized Train scenes only."""
from phase10_mix_bank import PLAN,render,rig,parallel,h,csv,json,Path,sha256,np,torch

TARGET=Path("/kaggle/working/absent_bank")


def worker(rank):
    torch.set_num_threads(1)
    TARGET.mkdir(exist_ok=True,parents=True)
    rows=[]
    with rig() as (t,r,_,_):
        base=t.m.cam_fovy[t.top],t.m.light_dir.copy(),t.m.mat_rgba.copy()
        todo=[x for x in PLAN["jobs"]["mix-bank"] if x["split"]=="train"][rank::3]
        for start in range(0,len(todo),32):
            records=[render(t,r,row,True,False,base) for row in todo[start:start+32]]
            shard=f"absent-{rank}-{start//32:03d}"
            path=TARGET/(shard+".npz")
            with path.open("xb") as f:
                np.savez_compressed(f,data=np.stack([x[0] for x in records]))
            digest=sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as data:
                rgb=data["data"]
            for j,(_,mask,rec) in enumerate(records):
                assert not mask.any() and sha256(rgb[j]).hexdigest()==rec["rgb_hash"]
                rows.append(dict(**rec,shard=shard,offset=j,sensor=digest))
            print("ABSENT",rank,len(rows),"/",len(todo),flush=True)
    return (rows,)


if __name__=="__main__":
    index,=Path("/kaggle/input").rglob("bank.csv")
    manifest=json.loads(Path("bank_info.json").read_text())["manifest"]
    assert sha256(index.read_bytes()).hexdigest()==manifest
    base=list(csv.DictReader(index.open()))
    pos={x["uid"][:-1]+"0":x for x in base if x["split"]=="train" and x["dr"]=="1" and x["present"]=="1"}
    assert len(pos)==2000
    parallel(worker,("absent",))
    file=h.OUT/"absent.csv"
    rows=list(csv.DictReader(file.open()))
    assert len(rows)==len({r["rgb_hash"] for r in rows})==2000 and {r["uid"] for r in rows}==pos.keys()
    assert not {x["rgb_hash"] for x in base}&{r["rgb_hash"] for r in rows}
    for r in rows:
        assert r["present"]==r["pixels"]==r["commands"]=="0" and r["valid"]=="1"
        assert all(r[k]==pos[r["uid"]][k] for k in
                   ("seed","scene","shape","group","split","distractor","dr","noise_sigma","fovy","alpha"))
    meta=dict(train=len(rows),validation=0,commands=0,bank=manifest,manifest=sha256(file.read_bytes()).hexdigest(),
              unique=2000,shards=len({r["shard"] for r in rows}),bytes=sum(p.stat().st_size for p in TARGET.glob("*.npz")))
    (h.OUT/"absent_info.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
