"""Held-out rendered sensor frames and separate evaluation masks for the frozen vote."""
from phase10_mix_bank import PLAN,render,rig,parallel,h,csv,json,Path,sha256,np,torch


def worker(rank):
    torch.set_num_threads(1)
    rows=[]
    with rig() as (t,r,_,_):
        base=t.m.cam_fovy[t.top],t.m.light_dir.copy(),t.m.mat_rgba.copy()
        for item in PLAN["jobs"]["mix-panel"][rank::3]:
            for present in (True,False):
                rgb,mask,row=render(t,r,item,True,present,base)
                assert mask.any()==present
                for name,x in (("sensor",rgb),("truth",mask)):
                    p=h.OUT/name
                    p.mkdir(exist_ok=True)
                    with (p/(row["uid"]+".npz")).open("xb") as f:
                        np.savez_compressed(f,data=x)
                row["mask_hash"]=sha256(mask).hexdigest()
                rows.append(row)
    return (rows,)


if __name__=="__main__":
    parallel(worker,("panel",))
    index=h.OUT/"panel.csv"
    rows=list(csv.DictReader(index.open()))
    assert len(rows)==len({r["rgb_hash"] for r in rows})==240
    info=dict(commands=0,rows=len(rows),manifest=sha256(index.read_bytes()).hexdigest(),
              allocation=sha256(Path("allocation.json").read_bytes()).hexdigest())
    (h.OUT/"panel_info.json").write_text(json.dumps(info,indent=2))
