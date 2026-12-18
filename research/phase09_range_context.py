"""Private CPU, read-only diagnostic. Reconstruct observed input subsets from paired trials."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def features(q,frame,row,average):
    # No use of measured object pose. TCP-relative inputs omitted, since the
    # original FK cache is not part of the recorded state at every boundary.
    assert frame>=8
    now = q[frame]
    hist = (now-q[frame-np.arange(1,9)]).ravel()
    yaw = float(row["axis_est"])
    return {"q":now,"hist":hist if average is None else average,
            "xy":np.array([float(row["x_est"]),float(row["y_est"])]),
            "axis_width":np.array([np.cos(2*yaw),np.sin(2*yaw),float(row["width_mm"])*.001])}


def main():
    source, = INPUT.rglob("segments.csv")
    seeds = sorted(int(r["seed"]) for r in rows(source)
                   if r["split"]=="train" and r["mode"]=="fsm" and int(r["success"]))
    assert len(set(seeds))==len(seeds)==17 and set(seeds)<=set(range(2960000,2960018))
    windows = {}
    for stage in ("lower","close"):
        windows[stage] = np.stack([np.load(source.with_name(f"{s}_{stage}.npz"))["x"] for s in seeds])
    average = windows["close"][:,6:54].mean(0)
    sha = hashlib.sha256(average.tobytes()).hexdigest()
    assert sha=="499ebac2df98602c000268df001a2d00522aa082d7dfccc5fc22e9f4373d3aef"
    model = np.load(source.with_name("goal.npz"))
    assert len(model["mx"])==63
    combined = np.vstack(list(windows.values()))[:,:63]
    np.testing.assert_allclose(model["mx"],combined.mean(0),atol=1e-12)
    np.testing.assert_allclose(model["scale"],np.maximum(combined.std(0),1e-5),atol=1e-12)
    samples = []
    count = set()
    for csvfile in INPUT.rglob("trials.csv"):
        for row in rows(csvfile):
            if row.get("group") not in ("pA","pB") or row["policy"] not in ("goal","goal_history"):
                continue
            count.add(row["track"])
            d = np.load(csvfile.with_name(row["track"]+".npz"))
            for state,key in (("DESCEND","lower"),("GRASP","close")):
                if state not in row["states"].split("|"):
                    continue
                indices = np.flatnonzero(d["state"]==state)
                # Preflight veto before actuation leaves the decision pose as the final sample.
                frame = indices[0] if indices.size else len(d["q"])-1
                if not indices.size:
                    assert row["failure"]==state
                if key=="close":
                    assert int(row["close_step"])==20*frame
                mean = average if row["policy"]=="goal_history" and key=="close" else None
                x = features(d["q"],frame,row,mean)
                record = dict(track=row["track"],group=row["group"],seed=row["seed"],policy=row["policy"],
                              stage=key,issued=int(indices.size),reason=row["reason"],complete=row["complete"])
                for name,ix in (("q",slice(6)),("hist",slice(6,54)),("xy",slice(54,56)),
                                ("axis_width",slice(60,63))):
                    train = windows[key][:,ix]
                    excess = np.maximum(train.min(0)-x[name],x[name]-train.max(0))
                    record[name+"_outside"] = int((excess>1e-12).sum())
                    record[name+"_peak_z"] = np.max(abs((x[name]-model["mx"][ix])/model["scale"][ix]))
                samples.append(record)
    assert len(count)==120
    with (OUT/"context.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(samples,key=lambda r:(r["track"],r["stage"])))
    info = dict(train=seeds,history_sha=sha,runs=len(count),evaluated=len(samples),
                goal_sha=hashlib.sha256(source.with_name("goal.npz").read_bytes()).hexdigest())
    (OUT/"context.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    main()
