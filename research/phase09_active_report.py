"""9q/9r. Summaries of versioned Kaggle outputs. No simulation, fitting or predictions."""
from collections import Counter, defaultdict
import csv
import json
from math import degrees, isclose, sqrt
from statistics import median

from phase09_active_layout import VIEWS, Y_MM, cases
from phase09_range_archive import ROOT, OUT, read
from phase09_range_report import rate

ACTIVE = ROOT/"results/phase09-active-v1"
SOURCE = ROOT/"results/phase09-source-audit-v1"
EMPTY = ("old", "new", "edge")


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def indexed(rows):
    by_seed = defaultdict(dict)
    for r in rows:
        views = by_seed[int(r["seed"])]
        assert r["view"] not in views
        views[r["view"]] = r
    layouts = list(cases())
    assert len(by_seed) == len(layouts) == 252
    groups = defaultdict(list)
    for split, seed, layout in layouts:
        views = by_seed[seed]
        assert views.keys() == VIEWS.keys()
        for r in views.values():
            assert (r["split"], r["shape"]) == (split, layout.shape)
            assert tuple(float(r[k]) for k in ("dest_x","dest_y","dest_yaw")) == layout.dest
            assert (float(r["cube_x"]), float(r["cube_y"])) == layout.cube[:2]
            assert int(r["inside"]) == (abs(layout.dest[1])*1000 <= Y_MM)
            assert int(r["allowed"]) == (r["reason"] == "clear")
            assert int(r["retries"]) == (r["first"] != "clear")
            good = (split in EMPTY and r["reason"] == "clear" and r["name"] == layout.shape
                    and float(r["error_mm"]) <= 10)
            assert int(r["correct_clear"]) == good
            assert int(r["allowed"]) == int(r["false_clear"]) + good
        groups[split].append(views)
    return groups


def regression(old):
    prev = {r["seed"]: r for r in read(OUT/"trials.csv")
            if r["group"] in ("oC","oD","pB") and r["policy"] == "fsm"}
    retries = Counter(e["track"] for e in read(OUT/"events.csv")
                      if e["state"] == "RECOVERY" and e["previous"] == "OBSERVE")
    assert len(prev) == len(old) == 90
    for row in old:
        r = row["home"]
        p = prev[r["seed"]]
        assert all(abs(float(p[k])-float(r[k])) < 1e-9
                   for k in ("cube_x","cube_y","dest_x","dest_y","dest_yaw"))
        assert (r["reason"] == "clear") == (p["failure"] != "OBSERVE")
        if r["reason"] != "clear":
            assert p["reason"] == "bin_"+r["reason"]
            assert int(p["issued"]) == 0 and retries[p["track"]] == 1


def view_table(groups):
    rows = []
    for split, scenes in groups.items():
        for view in (*VIEWS, "home_or_yaw"):
            names = ("home", "yaw_minus", "yaw_plus") if view == "home_or_yaw" else (view,)
            pairs = [(int(s["home"]["correct_clear"]), max(int(s[n]["correct_clear"]) for n in names))
                     for s in scenes]
            fp = sum(max(int(s[n]["false_clear"]) for n in names) for s in scenes)
            rows.append(dict(split=split, view=view, **rate(sum(y for x,y in pairs),len(pairs)),
                             gained=pairs.count((0,1)), lost=pairs.count((1,0)), false_clear=fp))
    return rows


def threshold(groups):
    rows = []
    for split in EMPTY:
        home = [s["home"] for s in groups[split]]
        for key in ("all","inside","outside"):
            cases_y = [r for r in home if key == "all" or int(r["inside"]) == (key=="inside")]
            counts = Counter(r["reason"] for r in cases_y)
            rows.append(dict(split=split, region=key, **rate(counts["clear"],len(cases_y)),
                             occluded=counts["occluded"], uncertain=counts["uncertain"],
                             rule_hits=sum(r["inside"] != r["allowed"] for r in cases_y)))
    return rows


def active():
    groups = indexed(read(ACTIVE/"views.csv"))
    regression(groups["old"])
    write(ACTIVE/"paired.csv", view_table(groups))
    write(ACTIVE/"threshold.csv", threshold(groups))
    summary = {}
    for split in EMPTY:
        s = groups[split]
        lost = [int(j["no_arm"]["lost_rim_px"]) for j in s if not int(j["home"]["allowed"])]
        summary[split] = dict(scenes=len(s), failed=len(lost),
                              lost_pixels_min_median_max=[min(lost),median(lost),max(lost)],
                              retry_gain=sum(j["home"]["first"]!="clear" and j["home"]["reason"]=="clear"
                                             for j in s))
    (ACTIVE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def lineage():
    real = json.loads((ROOT/"results/phase09-compare-v1/frozen_test.json").read_text())
    sim = json.loads((ROOT/"results/phase09-scale-v1/training.json").read_text())
    paired = json.loads((OUT/"runs.json").read_text())["runs"]
    split = json.loads((ROOT/"results/phase09-compare-v1/splits.json").read_text())["100"]
    assert sim["split_summary"]["100"] == split
    rows = []
    for k in ("bc", "act", "diffusion"):
        a = real["weights"][k]
        b = sim["runs"][k+"_100"]
        assert a["sha256"] != b["sha256"]
        if k == "act":
            assert all(paired[j]["models"]["act"] == b["sha256"] for j in ("paired1","paired2"))
        rows.append(dict(model=k, real=a["sha256"], synth=b["sha256"],
                         real_file=a["file"], synth_file=b["checkpoint"],
                         real_epoch=a["epoch"], synth_epoch=b["epoch"],
                         reused_for_range_jaw=int(k=="act")))
    return split, rows


def pooled(rows):
    """Pool squared errors over elements. A frame is not an independent demonstration."""
    result = dict(key=rows[0]["key"], episodes=len(rows))
    for key in ("frames","moving","closing","expert_closer","closure_direction"):
        result[key] = sum(int(r[key]) for r in rows)
    for name in ("all","arm","jaw","moving","closing"):
        total = sum(float(r[name+"_sse"]) for r in rows)
        count = sum(int(r[name+"_n"]) for r in rows)
        result[name+"_deg"] = sqrt(total/count) if count else None
    result["predict_s"] = sum(float(r["predict_s"]) for r in rows)
    return result


def audit_source(data, metadata):
    split, sources = lineage()
    assert metadata["split"] == split["split_sha256"]
    for model in sources:
        for origin in ("real","synth"):
            assert model[origin] == metadata["models"][model["model"]][origin]
    sizes = {r["seed"]:r["frames"] for r in metadata["validation"]}
    assert len(sizes) == 13 and sum(sizes.values()) == split["validation_frames"]
    assert len(data) == len(sizes)*7
    groups = defaultdict(list)
    labels = {"hold"} | {domain+"_"+w["model"] for w in sources for domain in ("real","sim100")}
    for r in data:
        groups[r["key"]].append(r)
        n = sizes[int(r["seed"])]
        assert n == int(r["frames"]) == int(r["jaw_n"])
        assert int(r["all_n"]) == 6*n and int(r["arm_n"]) == 5*n
        assert int(r["moving_n"]) == 6*int(r["moving"])
        assert int(r["closing_n"]) == int(r["closing"])
    assert groups.keys() == labels
    for rows in groups.values():
        assert len(rows) == len(sizes) and {int(r["seed"]) for r in rows} == sizes.keys()
    for seed in sizes:
        assert len({(r["moving"],r["closing"],r["expert_closer"]) for r in data
                    if int(r["seed"])==seed}) == 1
    return [pooled(group) for group in groups.values()]


def source():
    metadata = json.loads((SOURCE/"source_audit.json").read_text())
    scores = audit_source(read(SOURCE/"episode_errors.csv"),metadata)
    reference = scores[0]
    assert reference["key"]=="hold"
    for r in scores:
        r["reduction_vs_hold_pct"] = 100*(1-r["all_deg"]/reference["all_deg"])
    write(SOURCE/"scores.csv",scores)


def withdrawal():
    """Compare only the overlapping development strata of two old CPU runs."""
    real = read(ROOT/"results/phase09-compare-v1/shadow.csv")
    synth = read(ROOT/"results/phase09-scale-v1/scale_shadow.csv")
    frames = read(ROOT/"results/phase09-compare-v1/shadow_frames.csv")
    a = {(int(r["seed"]),r["policy"]):r for r in real}
    b = {(int(r["seed"]),r["key"]):r for r in synth}
    assert len(a)==len(real)==13 and len(b)==len(synth)==25
    samples = []
    for seed in range(2930000,2930004):
        def measurement(table, key):
            r = table[seed,key]
            if key == "none":
                assert int(r["frames"])==0
                return r["reason"]
            assert r["reason"]=="COMPLETE" and int(r["frames"])==108
            value = float(r["rmse_rad"])
            if table is a:
                seq = [x for x in frames if x["policy"]==key and int(x["seed"])==seed]
                assert len(seq)==108
                assert isclose(value**2,sum(float(x["mse_rad2"]) for x in seq)/108,
                               rel_tol=1e-10)
            return degrees(value)
        if (seed,"none") in a:
            stop = measurement(a,"none")
            assert stop == measurement(b,"none")
            samples.append(dict(seed=seed, model="none", frames=0, reason=stop))
            continue
        hold = measurement(a,"persistence")
        assert isclose(hold,measurement(b,"persistence"),rel_tol=1e-10)
        for k in ("bc","act","diffusion"):
            samples.append(dict(seed=seed,model=k,frames=108,reason="RETRACT",
                                real_deg=measurement(a,k), hold_deg=hold,
                                sim50_deg=measurement(b,k+"_50"),
                                sim100_deg=measurement(b,k+"_100")))
    results = []
    for k in ("bc","act","diffusion"):
        rows = [r for r in samples if r["model"]==k]
        total = sum(r["frames"] for r in rows)
        score = {key:sqrt(sum(r[key]**2*r["frames"] for r in rows)/total)
                 for key in ("real_deg","hold_deg","sim50_deg","sim100_deg")}
        results.append(dict(model=k, episodes=len(rows), frames=total, **score,
                     change_100_vs_50_pct=100*(score["sim100_deg"]/score["sim50_deg"]-1)))
    return samples, results


if __name__ == "__main__":
    active()
    write(SOURCE/"lineage.csv",lineage()[1])
    cases_r,summary_r = withdrawal()
    write(SOURCE/"withdrawal.csv",cases_r)
    write(SOURCE/"withdrawal_summary.csv",summary_r)
    if (SOURCE/"source_audit.json").is_file():
        source()
