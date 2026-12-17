"""Train proposal classifiers on synthetic Train, freeze on Validation, evaluate held-out scenes."""
import json
from pathlib import Path
import resource
from time import perf_counter

import joblib
import numpy as np

import phase09_multiscore as score
from phase09_domain import MODES, SPLITS
from phase09_multiscore import cat, h, ins, metrics


def classify(model, samples, rows, mode):
    preds, ms = [], []
    for item, row in zip(samples, rows, strict=True):
        start = perf_counter()
        preds.append(ins.classify(model, item[mode]))
        ms.append(row[mode+"_ms"]+1000*(perf_counter()-start))
    return preds, ms


def agnostic(rows, predictions):
    truth = [dict(gt=[dict(cls=0, box=t["box"]) for t in r["gt"]]) for r in rows]
    boxes = [np.column_stack((p[:, :4], np.ones(len(p)), np.zeros(len(p)))) for p in predictions]
    return metrics.scores(metrics.matches(truth, boxes, 0), 1.)


def main():
    result, models, cutoffs = score.Scores(), {}, {}
    record = dict(source=h.digest(Path(__file__)), scoring=h.digest(Path(score.__file__)),
                  fit_s={}, val_pass=[], locked_thresholds={}, depth_proposals={})
    _, inputs, rows = score.data("train")
    for mode in MODES:
        start = perf_counter()
        training = [pair for frame, row in zip(inputs, rows, strict=True)
                    for pair in ins.training_rows(frame[mode], row["gt"])]
        models[mode] = ins.fit(training)
        record["fit_s"][mode] = perf_counter()-start
        joblib.dump(models[mode], h.OUT/(mode+".joblib"))
    seen = {r["hash"] for r in rows}
    loc, diagnostics = [], []
    for split in list(SPLITS)[1:]:
        _, inputs, rows = score.data(split)
        assert len({r["hash"] for r in rows}-seen) == len(rows)
        seen.update(r["hash"] for r in rows)
        for mode in MODES:
            preds, ms = classify(models[mode], inputs, rows, mode)
            if split == "validation":
                cutoffs[mode] = ins.threshold(rows, preds, cat.NAMES)
            masks = [v[mode] for v in inputs]
            file = h.OUT/(mode+".joblib")
            stats = result.add(mode, rows, preds, cutoffs[mode], ms, file.stat().st_size, masks)
            if mode == "depth":
                record["depth_proposals"][split] = agnostic(rows, preds)
                values = score.location_metrics(rows, preds, masks, cutoffs[mode])
                loc.extend(score.locations(values, split))
                by_class = {r["name"]:r for r in loc if r["split"] == split}
                if split in ("validation", "test"):
                    passed = [s["name"] for s in stats if min(s["precision"],s["recall"]) >= .90
                              and s["gt"] >= 5 and s["name"] in by_class
                              and by_class[s["name"]]["depth_p95_mm"] <= 10]
                    if split == "validation":
                        record["val_pass"] = passed
                    else:
                        record["verified"] = [n for n in record["val_pass"] if n in passed]
                for row, p in zip(rows, preds, strict=True):
                    diagnostics.append(dict(seed=row["seed"], split=split, requested=row["focus"],
                                            n=len(p), accept_count=int(((p[:,4]>=cutoffs[mode]) &
                                                                       (p[:,5]>=0)).sum())))
            print(split, mode, result.summary[-1], flush=True)
    record.update(locked_thresholds=cutoffs, classes=cat.NAMES, depth=h.digest(h.OUT/"depth.joblib"),
                  rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    result.write("regions")
    h.write("locations.csv", loc)
    h.write("proposal_counts.csv", diagnostics)
    print("Verified", record["verified"])
    (h.OUT/"regions.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    main()
