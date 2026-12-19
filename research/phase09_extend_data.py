"""9r-f private CPU. Fixed attempts, strict admission, sensor-only training samples."""
import csv
from hashlib import sha256
import json
import shutil
import sys
from time import perf_counter, sleep

import numpy as np
import torch

from phase09_experts import capture, signature
from phase09_extend_spec import SHARD, cases, fixture, admission
from phase09_payload_eval import Task, rig, measure, h, parallel, fingerprint
import phase09_scale as scale
from phase09_scale_roll import read


def describe(path):
    with np.load(path,allow_pickle=False) as f:
        q = f["q"]
        action = f["action"]
        delta = np.diff(action[:,5])
        i = int(np.argmin(np.abs(q[:,5]-.34)))
        return dict(roll_min_rad=float(q[:,4].min()),roll_max_rad=float(q[:,4].max()),
                    roll_near_034_rad=float(q[i,4]),roll_travel_rad=float(np.abs(np.diff(q[:,4])).sum()),
                    closing_frames=int((delta<=-.001).sum()),jaw_min_rad=float(q[:,5].min()),
                    command_travel_rad=float(np.abs(np.diff(action,axis=0)).sum()))


def reference():
    _,_,desc = read("bc_100")
    old = scale.pick(scale.files("train_a")+scale.files("train_b"),100)
    assert desc["train"] == [int(r["seed"]) for r in old]
    rows = []
    for r in old:
        path = r["path"]
        assert sha256(path.read_bytes()).hexdigest() == r["sha256"] == desc["files"][path.name]
        rows.append(dict(seed=r["seed"],shape=r["shape"],retries=r["retries"],**describe(path)))
    h.write("reference.csv",rows)
    return desc


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    shard = int(sys.argv[1])
    rows,events,plans = [],[],[]
    with rig() as args:
        t = args[0]
        # runtime() puts the offline wheel on sys.path inside each spawned worker only.
        (h.OUT/f"worker_{index}_version.json").write_text(json.dumps(dict(
            mujoco=t.mj.__version__,torch=str(torch.__version__),python=sys.version,
            numpy=np.__version__)))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for group,seed in list(cases(shard))[index::3]:
                scene = fixture(group,seed)
                task = Task(args,seed,"E",{},camera)
                row,ev = measure(task,scene,group,"E")
                row.update(scene=fingerprint(scene),moves=len(task.looks),**signature(task.tape))
                obs = [r for r in task.readings if r["state"]=="OBSERVE"]
                row.update(home_clear=int(obs[0]["top"]=="clear"),reobserved=int(obs[-1]["why"]=="clear"),
                           route="|".join(str(p.get("method","")) for p in task.plans),
                           cube_radius_mm=1000*np.linalg.norm(scene.cube[:2]),
                           dest_radius_mm=1000*np.linalg.norm(scene.dest[:2]))
                row["category"] = admission(row)
                row["accepted"] = int(row["category"]=="normal")
                if row["category"] in ("normal","recovery"):
                    export = capture(t,camera,task.tape,seed)
                    assert export["frames"] == row["frames"] == row["commands"]//20
                    # Keep the independent trajectory audit hash separate from the training file.
                    row["audit_sha256"] = row["sha256"]
                    row.update(export, **describe(h.OUT/export["file"]))
                else:
                    row["audit_sha256"] = row.pop("sha256")
                rows.append(row)
                events.extend(ev)
                plans.extend(dict(track=row["track"],**p) for p in task.plans)
                h.write(f"extend_worker{index}.csv",rows)
                print(f"worker {index} {len(rows)}/{SHARD//3} {group} {seed} {row['category']} "
                      f"{row['reason']} {row.get('bytes',0)} bytes",flush=True)
    return rows,events,plans


def main():
    tic = perf_counter()
    shard = int(sys.argv[1])
    samples = list(cases(shard))
    scenes = {fingerprint(fixture(g,s)) for g,s in samples}
    assert len(scenes) == len(samples) == SHARD
    free = shutil.disk_usage(h.OUT).free
    # Allow 30 MiB per successful demo plus 512 MiB for audits and metadata.
    if free < (30*SHARD+512)*2**20:
        raise OSError("insufficient free space for preserved outputs")
    desc = reference()
    assert {s for _,s in samples}.isdisjoint(desc["train"]+desc["validation"])
    parallel(worker,("attempts","extend_events","extend_plans"))
    with (h.OUT/"attempts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == SHARD and {r["scene"] for r in rows} == scenes
    counts = {}
    for key in ("normal","recovery","quality_hold","failure","incident"):
        group = [r for r in rows if r["category"]==key]
        counts[key] = len(group)
        if group and key in ("normal","recovery"):
            fields = ("seed","shape","category","accepted","strict","home","physical","poses",
                      "file","frames","bytes","sha256")
            h.write("extend_"+key+".csv",[{k:r[k] for k in fields} for r in group])
    assert len(list(h.OUT.glob("episode_*.npz"))) == counts["normal"]+counts["recovery"]
    for r in rows:
        assert sha256((h.OUT/(r["track"]+".npz")).read_bytes()).hexdigest()==r["audit_sha256"]
        if r.get("file"):
            assert sha256((h.OUT/r["file"]).read_bytes()).hexdigest()==r["sha256"]
    versions = [json.loads((h.OUT/f"worker_{i}_version.json").read_text()) for i in range(3)]
    assert versions[0] == versions[1] == versions[2]
    report = dict(shard=shard, counts=counts, seconds=perf_counter()-tic, reference=desc["split_sha256"],
                  bytes=sum(int(r.get("bytes") or 0) for r in rows),free_start=free,
                  free_end=shutil.disk_usage(h.OUT).free,**versions[0])
    (h.OUT/"extend_data.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == "__main__":
    main()
