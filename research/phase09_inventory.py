"""Kaggle CPU, all mounted frames. Private review sheets, no object pseudo-labels."""
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import numpy as np
import pyarrow.parquet as pq

from phase02_clustering import read_input, digest, INPUT, SPLIT_HASH

OUT = Path("/kaggle/working")


def main():
    start = perf_counter()
    root, manifest, params, info = read_input()
    params.close()
    audit, = INPUT.rglob("video_alignment.json")
    report = json.loads(audit.read_text())
    assert report["split_sha256"] == SPLIT_HASH
    pairs = audit.with_name("video_pairs.parquet")
    assert digest(pairs) == report["pairs_sha256"]
    table = pq.read_table(pairs).to_pandas()
    episodes = pq.read_table(root/"meta/episodes").to_pylist()
    paired = set(table.episode_index)
    stats = dict(source=digest(Path(__file__)), split=SPLIT_HASH, pairs=len(table),
                 paired_episodes=len(paired), joint_episodes=sum(len(v) for v in manifest["episode_ids"].values()),
                 camera={}, numpy=np.__version__, opencv=cv2.__version__)
    rows, sheets = [], {}
    for view in ("overhead", "wrist"):
        name = "observation.images."+view
        prefix = "videos/"+name+"/"
        files = sorted((root/"videos"/name).rglob("*.mp4"))
        total, linked, complete, missing = 0, 0, 0, 0
        for file in files:
            rel = file.relative_to(root).as_posix()
            entry = report["streams"].get(rel)
            if entry:
                assert digest(file) == entry["sha256"]
            spans = []
            for e in episodes:
                chunk, idx = [e[prefix+k+"_index"] for k in ("chunk", "file")]
                if chunk is None or idx is None:
                    continue
                path = info["video_path"].format(video_key=name, chunk_index=int(chunk), file_index=int(idx))
                if path == rel:
                    a, b = [round(30*e[prefix+k+"_timestamp"]) for k in ("from", "to")]
                    spans.append((a, b, e["episode_index"]))
            spans.sort()
            assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(file), "-map", "0:v:0",
                   "-vf", "scale=240:180", "-vsync", "0", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
            blocks, i, j = {}, 0, 0
            print(view, file.name, len(spans), flush=True)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
                while True:
                    raw = proc.stdout.read(180*240*3)
                    if not raw:
                        break
                    image = np.frombuffer(raw, np.uint8).reshape(180, 240, 3)
                    while j < len(spans) and spans[j][1] <= i:
                        j += 1
                    if j < len(spans) and spans[j][0] <= i:
                        a, b, ep = spans[j]
                        linked += 1
                    else:
                        a, b, ep = i, i+1, -1
                    block = blocks.setdefault(ep, dict(bright=[], edges=[], change=[], preview={}, last=None))
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    block["bright"].append(gray.mean())
                    block["edges"].append((cv2.Sobel(gray, cv2.CV_16S, 1, 0).__abs__() > 65).mean())
                    if block["last"] is not None:
                        block["change"].append(cv2.absdiff(gray, block["last"]).mean())
                    block["last"] = gray
                    if ep != -1:
                        for k, offset in enumerate((0, (b-a)//3, 2*(b-a)//3, b-a-1)):
                            if i-a == offset:
                                block["preview"][k] = image.copy()
                    i += 1
                assert proc.wait() == 0
            if entry:
                assert entry["frames"] == i
            total += i
            for ep, block in blocks.items():
                n = len(block["bright"])
                if ep >= 0:
                    a, b, _ = next(t for t in spans if t[2] == ep)
                    complete += int(n == b-a)
                    missing += int(n != b-a)
                    sheets.setdefault(ep, {})[view] = block["preview"]
                rows.append(dict(view=view, file=file.name, episode=ep, paired=int(ep in paired), frames=n,
                                 mean_gray=np.mean(block["bright"]), mean_edge_fraction=np.mean(block["edges"]),
                                 change_p95=np.percentile(block["change"] or [0], 95)))
        stats["camera"][view] = dict(files=len(files), frames=total, linked=linked, unassigned=total-linked,
                                     complete=complete, partial=missing)
    assert all(set(sheets[e]) == {"overhead", "wrist"} for e in paired)
    # Keep only downscaled contact sheets in the private notebook. Never publish these images.
    order = sorted(sheets)
    for page, start_idx in enumerate(range(0, len(order), 10)):
        strips = []
        for ep in order[start_idx:start_idx+10]:
            tiles = []
            for view, k in (("overhead", 0), ("overhead", 1), ("overhead", 2), ("overhead", 3),
                            ("wrist", 1), ("wrist", 2)):
                tiles.append(sheets[ep].get(view, {}).get(k, np.zeros((180, 240, 3), np.uint8)))
            strip = np.hstack(tiles)
            cv2.putText(strip, str(ep), (3, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 0, 255), 2)
            strips.append(strip)
        assert cv2.imwrite(str(OUT/f"private_{page}.jpg"), np.vstack(strips))
    with (OUT/"streams.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    stats.update(episodes_any=len(order), seconds=perf_counter()-start, sheets=(len(order)+9)//10)
    print(stats)
    (OUT/"inventory.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
