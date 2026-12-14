"""Kaggle CPU. Verify saved Train masks and compare adjacent frame links by clip."""
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter
import zlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from phase02_clustering import INPUT, SPLIT_HASH, digest, read_input

OUT = Path("/kaggle/working/track_audit")
RUN_SHA = "602a0af8b110255298581efe571a27580e296afbd49c0d21941db4c8ada0b8c3"


def audit_view(results, view, rows, threshold):
    path = results.with_name(view["view"]+"_pseudo.jsonl")
    assert digest(path) == view["pseudo_sha256"]
    tracks = defaultdict(list)
    clips = defaultdict(list)
    counts = Counter()
    masks = 0
    with path.open() as file:
        for line, row in zip(file, rows, strict=True):
            item = json.loads(line)
            assert item["image"] == row[view["view"]+"_path"] and not item["verified"]
            assert (item["frame"], item["episode"], item["clip"], item["anchor"]) == (
                row["frame_index"], row["episode_index"], row["clip"], row["anchor"])
            ids = set()
            for obj in item["predictions"]:
                packed = zlib.decompress(base64.b64decode(obj["mask_bits"], validate=True))
                mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(480,640)
                m = cv2.moments(mask, binaryImage=True)
                area = m["m00"]
                assert area == obj["area_px"] > 0
                xy = [m["m10"]/area, m["m01"]/area]
                assert np.allclose(xy, obj["centroid_px"], atol=1e-6, rtol=0)
                masks += 1
                if row["anchor"] and obj["score"] >= threshold:
                    counts[obj["label"]] += 1
                if row["clip"] and obj["score"] >= threshold:
                    tid = obj["track"]
                    assert tid is not None and tid not in ids
                    ids.add(tid)
                    tracks[tid].append((item["episode"],item["frame"],obj["label"],xy))
                else:
                    assert obj["track"] is None
            if row["clip"]:
                clips[item["episode"]].append(ids)
    assert masks == view["masks"] and len(clips) == 34
    assert counts == view["thresholds"][str(threshold)]["classes"]
    assert Counter(str(len(t)) for t in tracks.values()) == view["track_length_counts"]
    labels, radii = Counter(), []
    for history in tracks.values():
        ep, frame, label, centers = zip(*history)
        assert len(set(ep)) == len(set(label)) == 1 and np.all(np.diff(frame) == 1)
        if len(history) == 15:
            labels[label[0]] += 1
            radii.append(float(np.max(np.linalg.norm(centers-np.median(centers,axis=0),axis=1))))
    rates = {}
    links = total = 0
    for ep, series in clips.items():
        assert len(series) == 15
        n = sum(map(len,series[:-1]))
        success = sum(len(a & b) for a,b in zip(series,series[1:]))
        if n:
            rates[ep] = success / n
        links += success
        total += n
    assert links == sum(len(t)-1 for t in tracks.values())
    return dict(camera=view["view"], masks_checked=masks, tracks=len(tracks),
                opportunities=total, links=links, pooled_rate=links/total, valid_clips=len(rates),
                macro_rate=float(np.mean(list(rates.values()))), full_clip=len(radii),
                full_clip_labels=labels, full_clip_radius_p50_p95_px=np.percentile(radii,[50,95]).tolist(),
                full_clip_within_px={str(t):sum(r <= t for r in radii) for t in (2,5,10)}), rates


def calibration_fields(root, info):
    pattern = re.compile(r"calib|intrinsic|extrinsic|distort|hand.?eye|camera.?matrix|focal|principal.?point|homograph|depth|pose.?cam", re.I)
    def keys(obj):
        if isinstance(obj,dict):
            for key, value in obj.items():
                yield key
                yield from keys(value)
        elif isinstance(obj,list):
            for value in obj:
                yield from keys(value)
    names = set(keys(info))
    for path in root.rglob("*.parquet"):
        names.update(pq.read_schema(path).names)
    files = [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()]
    return dict(metadata_and_schema_hits=sorted(k for k in names if pattern.search(k)),
                file_hits=sum(bool(pattern.search(f)) for f in files), file_count=len(files),
                pattern=pattern.pattern)


def main():
    start = perf_counter()
    root, split, pca, info = read_input()
    pca.close()
    src, = INPUT.rglob("candidates.json")
    samples, = INPUT.rglob("sample_summary.json")
    run = json.loads(src.read_text())
    manifest = samples.with_name("train_samples.json")
    assert digest(src) == RUN_SHA and digest(samples) == run["samples_sha256"]
    assert digest(manifest) == json.loads(samples.read_text())["manifest_sha256"]
    assert run["split_sha256"] == SPLIT_HASH
    rows = json.loads(manifest.read_text())
    assert len(rows) == 646 and all(row["episode_index"] in split["episode_ids"]["train"] for row in rows)
    summaries, rates = zip(*(audit_view(src,v,rows,run["track_conf"]) for v in run["views"]))
    assert [v["camera"] for v in summaries] == ["overhead","wrist"]
    a,b = rates
    paired = sorted(a.keys() & b.keys())
    x,y = np.array([[a[i],b[i]] for i in paired]).T
    diff = x-y
    report = dict(source_sha256=digest(Path(__file__)), run_sha256=RUN_SHA,
                  split_sha256=SPLIT_HASH, views=summaries, paired_clips=len(paired),
                  overhead_higher=int((diff>0).sum()), equal=int((diff==0).sum()),
                  paired_mean_delta=float(diff.mean()), paired_median_delta=float(np.median(diff)),
                  calibration_search=calibration_fields(root,info), opencv=cv2.__version__,
                  numpy=np.__version__, seconds_before_plot=perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"track_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    axes[0].scatter(x,y,alpha=.7)
    axes[0].plot([0,1],[0,1],"--",color="gray")
    axes[0].set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel="Overhead",ylabel="Wrist",
                title=f"Adjacent-frame link rate | {len(paired)} paired clips")
    for v in summaries:
        points = v["full_clip_within_px"]
        axes[1].plot([2,5,10],[n/v["full_clip"] for n in points.values()],"o-",
                     label=f'{v["camera"]} (n={v["full_clip"]})')
    axes[1].set(xticks=[2,5,10],ylim=(-.02,1.02),xlabel="Maximum radius from median centroid (px)",
                ylabel="Fraction within radius",title="Tracks spanning all 15 frames")
    axes[1].legend()
    fig.savefig(OUT/"track_audit.png",dpi=140)
    print(report,flush=True)


if __name__ == "__main__":
    main()
