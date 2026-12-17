"""Read-only Kaggle check of the existing logs and four refusals. No new motion."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import phase09_detection_scenes as scenes
import phase09_hover as h
import phase09_localize as loc
import phase09_yolo as yolo


def check_motion():
    file, = h.INPUT.rglob("trace.csv")
    log = json.loads(file.with_name("approach.json").read_text())
    assert h.digest(file) == log["trace"]
    assert h.digest(file.with_name("approach.csv")) == log["cases"]
    with file.with_name("approach.csv").open() as f:
        selected = {int(r["seed"]): r for r in csv.DictReader(f) if r["commanded"] == "True"}
    samples = defaultdict(list)
    with file.open() as f:
        for row in csv.DictReader(f):
            samples[int(row["seed"])].append(row)
    assert samples.keys() == selected.keys()
    results = []
    for seed, rows in samples.items():
        assert [int(r["frame"]) for r in rows] == list(range(1, 91))
        r = selected[seed]
        tcp = np.array([[float(t[k]) for k in ("x", "y", "z")] for t in rows])
        offset = tcp[-15:] - [float(r["true_x"]), float(r["true_y"]), h.Z+.05]
        xy = 1000*np.linalg.norm(offset[:, :2], axis=1).max()
        dz = 1000*np.max(abs(offset[:, 2]))
        step = 1000*np.linalg.norm(np.diff(tcp[-16:], axis=0), axis=1).max()
        gap = min(float(t["gap_mm"]) for t in rows)
        shift = max(float(t["shift_mm"]) for t in rows)
        no_touch = not any(int(t["touched"]) for t in rows) and r["bin_contact"] == "False"
        ok = xy <= 20 and dz <= 15 and step <= 1 and gap >= 30 and shift <= 2 and no_touch
        assert ok == (r["success"] == "True")
        results.append([xy, dz, step, gap, shift])
    return dict(trace=log["trace"], runs=len(results), frames=sum(map(len, samples.values())),
                worst_xy_dz_step_mm=np.max(results, axis=0)[:3].tolist(),
                min_gap_mm=min(t[3] for t in results), max_shift_mm=max(t[4] for t in results))


def main():
    result = check_motion()
    net, cuts, checkpoint = loc.model()
    result.update(checkpoint=checkpoint, cuts=cuts, source=h.digest(Path(__file__)), refusals=[])
    mj, m, d, opts, (qa, ua, *_) = scenes.setup()
    with mj.Renderer(m, height=h.HEIGHT, width=h.WIDTH) as renderer:
        for seed in (6015, 510005, 510014, 510017):
            scene = (h.sample(seed, "single") if seed == 6015 else
                     scenes.layout("pair", seed, np.random.default_rng(seed)))
            scenes.reset(mj, m, d, qa, ua, scene)
            rgb = scenes.render(renderer, mj, d, opts)
            preds, = yolo.predict(net, rgb[None])
            top = [preds[preds[:, 5] == c, 4] for c in range(2)]
            n, _, ambiguity = h.center(rgb)
            result["refusals"].append(dict(seed=seed, orange_pixels=n, ambiguous=bool(ambiguity),
                best=[float(s.max()) if len(s) else None for s in top],
                counts=[int((s >= t).sum()) for s, t in zip(top, cuts, strict=True)]))
    print(result, flush=True)
    (h.OUT/"audit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
