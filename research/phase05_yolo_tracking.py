"""Phase 5e. Kaggle-only Train diagnostics. Candidate detections and IDs are unverified."""
import base64
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile
import zlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
import torch

import phase05_yolo_check as api

OUT = Path("/kaggle/working/vision_candidates")
VIEWS = ("overhead", "wrist")
SAMPLE_SHA = "5165fa68e2b53d594cdeed65c95fce91ed4433c770744d2f0e282d726f7470a7"
CHECK_SHA = "1d8a94440478c15447c0cc157ca25407ab04ccb79fa9239d9a835f1b0c17dcbd"
THRESHOLDS = (0.10, 0.25, 0.50)
TRACK_CONF, TRACK_IOU = 0.25, 0.30


def inputs():
    samples, = api.ROOT.rglob("sample_summary.json")
    checked, = api.ROOT.rglob("model_check.json")
    weights, = api.ROOT.rglob("yolo11n-seg.pt")
    assert api.digest(samples) == SAMPLE_SHA and api.digest(checked) == CHECK_SHA
    src = json.loads(samples.read_text())
    info = json.loads(checked.read_text())
    assert api.digest(Path(api.__file__)) == info["source_sha256"]
    assert api.digest(weights) == info["weight_sha256"]
    bundle = samples.with_name("train_views.zip")
    manifest = samples.with_name("train_samples.json")
    assert api.digest(manifest) == src["manifest_sha256"]
    return bundle, json.loads(manifest.read_text()), weights, checked.with_name(api.WHEEL), src, info


def instances(result):
    boxes = result.boxes.cpu()
    if len(boxes) == 0:
        return []
    masks = result.masks.data.cpu().numpy()
    detections = []
    for box, score, cls, mask in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                      boxes.cls.int().tolist(), masks, strict=True):
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480 and 0 <= score <= 1
        m = cv2.moments(np.uint8(mask), binaryImage=True)
        area = int(m["m00"])
        assert area > 0 and mask.shape == (480, 640)
        bits = zlib.compress(np.packbits(mask.astype(bool)).tobytes())
        detections.append(dict(cls=cls, label=result.names[cls], score=score, xyxy=box,
                               area_px=area, centroid_px=[m["m10"]/area, m["m01"]/area],
                               mask_bits=base64.b64encode(bits).decode("ascii"), track=None))
    return detections


def box_iou(a, b):
    if a["cls"] != b["cls"]:
        return 0.0
    x1, y1, x2, y2 = a["xyxy"]
    l, t, r, d = b["xyxy"]
    intersection = max(0, min(x2, r)-max(x1, l)) * max(0, min(y2, d)-max(y1, t))
    return intersection / ((x2-x1)*(y2-y1) + (r-l)*(d-t) - intersection)


def associate(previous, current, lengths):
    """Camera-local one-to-one matching. Never bridge missing detections or clip boundaries."""
    if previous and current:
        scores = np.array([[box_iou(a, b) for b in current] for a in previous])
        scores[scores < TRACK_IOU] = 0
        left, right = linear_sum_assignment(scores, maximize=True)
        for i, j in zip(left, right, strict=True):
            if scores[i, j] > 0:
                current[j]["track"] = previous[i]["track"]
    for detection in current:
        if detection["track"] is None:
            detection["track"] = len(lengths) + 1
        lengths[detection["track"]] += 1
    assert len(set(d["track"] for d in current)) == len(current)


def view_run(view, device, smoke):
    bundle, rows, weights, _, _, _ = inputs()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    model = api.load_model(weights, view)
    # Warm up only the interface. No artificial inputs enter the recorded metrics.
    for _ in range(3):
        api.predict(model, np.zeros((480, 640, 3), dtype=np.uint8), device)
    assert next(model.predictor.model.parameters()).device == device
    anchors = {str(t): {"images_with_candidates": 0, "candidates": 0, "classes": Counter()}
               for t in THRESHOLDS}
    lengths, times = Counter(), []
    episodes = frames = anchor_count = clip_count = mask_count = 0
    started = perf_counter()
    out = OUT/f"{view}_pseudo.jsonl"
    with ZipFile(bundle) as images, out.open("w") as output:
        for ep, group in groupby(rows, key=lambda row: row["episode_index"]):
            part = list(group)
            ids = [row["frame_index"] for row in part if row["clip"]]
            assert len(part) == 19 and len(ids) == 15 and np.all(np.diff(ids) == 1)
            previous = []
            for row in part:
                raw = images.read(row[view+"_path"])
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert bgr.shape == (480, 640, 3)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = perf_counter()
                result = api.predict(model, bgr, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append(1000*(perf_counter()-t0))
                assert result.boxes.data.device == device
                objects = instances(result)
                mask_count += len(objects)
                if row["anchor"]:
                    anchor_count += 1
                    for threshold in THRESHOLDS:
                        keep = [d["label"] for d in objects if d["score"] >= threshold]
                        counts = anchors[str(threshold)]
                        counts["images_with_candidates"] += int(bool(keep))
                        counts["candidates"] += len(keep)
                        counts["classes"].update(keep)
                if row["clip"]:
                    current = [d for d in objects if d["score"] >= TRACK_CONF]
                    associate(previous, current, lengths)
                    previous = current
                    clip_count += 1
                line = dict(image=row[view+"_path"], timestamp=row["timestamp"], episode=ep,
                            frame=row["frame_index"], clip=row["clip"], anchor=row["anchor"],
                            verified=False, predictions=objects)
                output.write(json.dumps(line, allow_nan=False)+"\n")
                frames += 1
            episodes += 1
            if smoke:
                break
    assert episodes == (1 if smoke else 34)
    assert (frames, anchor_count, clip_count) == (19*episodes, 5*episodes, 15*episodes)
    assert all(1 <= n <= 15 for n in lengths.values())
    summary = dict(view=view, device=str(device), episodes=episodes, images=frames, masks=mask_count,
                   anchors=anchor_count, thresholds=anchors, clip_images=clip_count,
                   tracks=len(lengths), track_length_counts=dict(Counter(lengths.values())),
                   tracks_at_least_5=sum(n >= 5 for n in lengths.values()),
                   predict_ms_p50_p95=np.percentile(times, [50, 95]).tolist(),
                   seconds=perf_counter()-started, pseudo_sha256=api.digest(out))
    if device.type == "cuda":
        summary.update(gpu=torch.cuda.get_device_name(device),
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)
    Path(f"{view}.json").write_text(json.dumps(summary, allow_nan=False))
    print(view, device, frames, "images", mask_count, "masks", flush=True)


def plot(views):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for v in views:
        cover = [v["thresholds"][str(t)]["images_with_candidates"]/v["anchors"] for t in THRESHOLDS]
        axes[0].plot(THRESHOLDS, cover, "o-", label=v["view"])
        axes[1].plot(range(1,16), [v["track_length_counts"].get(str(i),0) for i in range(1,16)],
                     "o-", label=v["view"])
    axes[0].set(xlabel="Confidence cutoff", ylabel="Fraction of anchor images with candidates",
                xticks=THRESHOLDS, ylim=(-.03, 1.03))
    axes[1].set(xlabel="Consecutive frames", ylabel="Candidate tracks", xticks=[1, 5, 10, 15])
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Train only | Unverified predictions")
    fig.savefig(OUT/"candidates.png", dpi=145)
    plt.close(fig)


def main(smoke):
    start = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    bundle, rows, _, wheel, src, info = inputs()
    assert api.digest(bundle) == src["bundle_sha256"] and len(rows) == 646
    assert len(set(row["episode_index"] for row in rows)) == 34
    api.install(wheel)
    if smoke:
        for view in VIEWS:
            view_run(view, torch.device("cpu"), True)
    else:
        assert torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
        jobs = [subprocess.Popen([sys.executable, __file__, view]) for view in VIEWS]
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f"Worker exit codes {codes}")
    views = [json.loads(Path(f"{v}.json").read_text()) for v in VIEWS]
    if not smoke:
        assert [v["device"] for v in views] == ["cuda:0", "cuda:1"]
        assert all("T4" in v["gpu"] and v["peak_allocated_mib"] > 0 for v in views)
        plot(views)
    report = dict(mode="first Train episode API check" if smoke else "Train only, no ground truth",
                  samples_sha256=SAMPLE_SHA, model_check_sha256=CHECK_SHA, source_sha256=api.digest(Path(__file__)),
                  weight_sha256=info["weight_sha256"], split_sha256=src["split_sha256"],
                  ultralytics=api.VERSION, torch=str(torch.__version__), cuda=torch.version.cuda,
                  numpy=np.__version__, opencv=cv2.__version__, scipy=scipy.__version__,
                  track_conf=TRACK_CONF, track_iou=TRACK_IOU, views=views, seconds=perf_counter()-start)
    target = "interface.json" if smoke else "candidates.json"
    (OUT/target).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in VIEWS:
        view_run(sys.argv[1], torch.device("cuda", VIEWS.index(sys.argv[1])), False)
    else:
        assert sys.argv[1:] in ([], ["--check"])
        main(smoke=sys.argv[1:] == ["--check"])
