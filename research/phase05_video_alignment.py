"""Phase 5a. Kaggle CPU audit of LeRobot v3 AV1 timestamps and camera pairing."""

from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phase02_clustering import SPLIT_HASH, digest, read_input

OUT = Path("/kaggle/working/phase05")
VIEWS = ("overhead", "wrist")
FPS = 30
LIMIT = 0.5 / FPS


def probe(path):
    # show_frames decodes frames. Packet timestamps alone would not prove decode success.
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_entries", "frame=pts,width,height:stream=codec_name,avg_frame_rate,time_base",
        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise ValueError(f"Decode error in {path}: {result.stderr[:400]}")
    parsed = json.loads(result.stdout)
    stream, = parsed["streams"]
    frames = parsed["frames"]
    if not frames or any((f["width"], f["height"]) != (640, 480) for f in frames):
        raise ValueError(f"Unexpected resolution in {path}")
    pts = np.array([int(f["pts"]) for f in frames]) * float(Fraction(stream["time_base"]))
    if not np.all(np.diff(pts) > 0):
        raise ValueError(f"Duplicate or decreasing PTS in {path}")
    if stream["codec_name"] != "av1" or abs(float(Fraction(stream["avg_frame_rate"])) - FPS) > 0.01:
        raise ValueError(f"Unexpected stream metadata {stream}")
    return pts, {**stream, "frames": len(pts), "width": 640, "height": 480, "sha256": digest(path)}


def nearest(pts, target):
    right = np.searchsorted(pts, target).clip(0, len(pts)-1)
    left = (right-1).clip(0)
    return np.where(np.abs(pts[left]-target) <= np.abs(pts[right]-target), left, right)


def summary_ms(errors):
    vals = np.abs(errors) * 1000
    return dict(zip(("p50", "p95", "max"), np.percentile(vals, [50, 95, 100]).tolist()))


def main():
    started = perf_counter()
    root, split, params, info = read_input()
    params.close()
    assert info["fps"] == FPS
    owner = {ep: s for s, eps in split["episode_ids"].items() for ep in eps}
    assert len(owner) == sum(map(len, split["episode_ids"].values()))
    meta = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            ep = row["episode_index"]
            if ep not in owner:
                continue
            files = {}
            for view in VIEWS:
                camera = "observation.images." + view
                prefix = f"videos/{camera}/"
                chunk, file_id = (row[prefix+k+"_index"] for k in ("chunk", "file"))
                if chunk is None or file_id is None:
                    continue
                rel = info["video_path"].format(video_key=camera, chunk_index=int(chunk), file_index=int(file_id))
                if (root/rel).is_file():
                    files[view] = (rel, float(row[prefix+"from_timestamp"]), float(row[prefix+"to_timestamp"]))
            if len(files) == len(VIEWS):
                assert ep not in meta
                meta[ep] = (row, files)
    counts = Counter(owner[ep] for ep in meta)
    assert counts == {s: d["video_candidates"] for s,d in split["counts"].items()}, counts
    columns = ["episode_index", "frame_index", "timestamp", "task_index"]
    data = pq.read_table(root/"data", columns=columns, filters=[("episode_index", "in", list(meta))])
    data = data.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    if any(data[k].null_count for k in columns):
        raise ValueError("Null timestamps or joint frame indices")
    ep_ids, frames, times, tasks = (data[k].to_numpy() for k in columns)
    pts, streams = {}, {}
    for rel in sorted({v[0] for _, files in meta.values() for v in files.values()}):
        print("Decoding", rel, flush=True)
        pts[rel], streams[rel] = probe(root/rel)
    errors = {v: [] for v in (*VIEWS, "cross_view", "joint_clock")}
    rejected, accepted = defaultdict(list), {}
    used = defaultdict(dict)
    for ep, (row, files) in meta.items():
        pick = np.flatnonzero(ep_ids == ep)
        t = times[pick].astype(float)
        if not len(t) or len(t) != row["length"] or not np.array_equal(frames[pick], np.arange(len(t))):
            raise ValueError(f"Joint rows missing or out of order in {ep}")
        clock_error = t - np.arange(len(t)) / FPS
        if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError(f"Non-monotone joint time in {ep}")
        if np.max(np.abs(clock_error)) >= LIMIT:
            rejected[ep].append("joint_clock")
        errors["joint_clock"].append(clock_error)
        pairs = {"episode_index": ep_ids[pick], "frame_index": frames[pick], "timestamp": t,
                 "split": [owner[ep]]*len(t), "task_index": tasks[pick]}
        offsets = {}
        for view in VIEWS:
            rel, start, end = files[view]
            if not np.isfinite([start,end]).all() or end <= start:
                raise ValueError(f"Invalid interval {ep} {view}")
            idx = nearest(pts[rel], start+t)
            actual = pts[rel][idx]
            offsets[view] = actual-start-t
            errors[view].append(offsets[view])
            if (np.max(np.abs(offsets[view])) >= LIMIT or np.any(np.diff(idx) != 1)
                    or np.any(actual < start-1e-4) or np.any(actual >= end-1e-4)
                    or abs(end-start-len(t)/FPS) >= LIMIT):
                rejected[ep].append(view)
            for i in idx:
                previous = used[rel].setdefault(int(i), ep)
                if previous != ep:
                    for affected in (previous, ep):
                        rejected[affected].append("shared_frame")
            pairs[view+"_file"] = [rel]*len(t)
            pairs[view+"_index"] = idx
            pairs[view+"_pts"] = actual
        delta = offsets["overhead"] - offsets["wrist"]
        errors["cross_view"].append(delta)
        if np.max(np.abs(delta)) >= LIMIT:
            rejected[ep].append("cross_view")
        accepted[ep] = pa.table(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    valid = sorted(set(accepted)-set(rejected))
    split_counts = {}
    for s in split["episode_ids"]:
        candidates = [ep for ep in meta if owner[ep]==s]
        ok = [ep for ep in valid if owner[ep]==s]
        split_counts[s] = {"candidates":len(candidates), "candidate_frames":sum(len(accepted[i]) for i in candidates),
                           "verified":len(ok), "verified_frames":sum(len(accepted[i]) for i in ok)}
    if valid:
        pq.write_table(pa.concat_tables([accepted[ep] for ep in valid]), OUT/"video_pairs.parquet")
    (OUT/"excluded.json").write_text(json.dumps({str(ep):sorted(set(tags)) for ep,tags in rejected.items()}))
    err = {k:np.concatenate(v) for k,v in errors.items()}
    fig, axes = plt.subplots(1,2,figsize=(11,4), layout="constrained")
    for name, values in err.items():
        axes[0].plot(np.linspace(0,100,len(values)), np.sort(np.abs(values))*1e3, label=name)
    axes[0].set(xlabel="Percentile", ylabel="Absolute timestamp difference (ms)", title="All candidate frames")
    axes[0].legend()
    axes[1].bar(list(split_counts), [d["candidate_frames"] for d in split_counts.values()], label="Candidate")
    axes[1].bar(list(split_counts), [d["verified_frames"] for d in split_counts.values()], width=0.5, label="Verified")
    axes[1].set(ylabel="Paired frames",title="Coverage by episode split")
    axes[1].legend()
    fig.savefig(OUT/"video_alignment.png", dpi=145)
    plt.close(fig)
    report = {"source_sha256":digest(Path(__file__)), "split_sha256":SPLIT_HASH, "inputs":split["input_hashes"],
              "streams":streams, "split_counts":split_counts, "candidate_frames":len(ep_ids),
              "verified_frames":sum(len(accepted[ep]) for ep in valid),
              "reason_counts":dict(Counter(t for tags in rejected.values() for t in set(tags))),
              "tolerance_ms":LIMIT*1000, "absolute_error_ms":{k:summary_ms(e) for k,e in err.items()},
              "task_count":int(len(np.unique(tasks))), "task_texts":sorted({t for row,_ in meta.values() for t in row["tasks"]}),
              "pairs_sha256":digest(OUT/"video_pairs.parquet") if valid else None,
              "ffprobe":subprocess.check_output(["ffprobe","-version"],text=True).splitlines()[0],
              "pyarrow":pa.__version__, "numpy":np.__version__, "seconds":perf_counter()-started,
              "peak_rss_mib_parent":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    (OUT/"video_alignment.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    main()
