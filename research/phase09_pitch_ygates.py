"""9y-a,c. Read-only analysis of archived CPU measurements. No controller imports."""
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
OUT = RESULT / "phase09-redesign-v1/history"
FIG = ROOT / "figures/phase09/redesign/history"
GATES = RESULT / "phase09-gates-v1"
STOP = ("target_scene", "blind_zone", "blind_sweep")
# Positive selection, never glob sibling holdout directories. Derived comparisons,
# transitions, predictions, failure lists and duplicate exports are not trials.
ARCHIVE = {
    "09-fsm": "pilot.csv fault.csv validation.csv test.csv regression.csv",
    "09-compare": "expert_train_a.csv",
    "09-goal": "segments.csv",
    "09-goal-contact": "size_trials.csv",
    "09-extend": "attempts.csv",
    "09-payload": "expert_experts.csv trials.csv pilot_trials.csv",
    "09-range": "trials.csv",
    "09-sight": "trials.csv dev[123]_trials.csv",
    "09-pair": "test-[abc]/trials.csv",
    "09-reflex": "check-*/trials.csv joint/trials.csv final-[abc]/trials.csv",
    "09-gates": "reference/trials.csv development/trials.csv ledger/trials.csv final-[abc]/trials.csv",
    "09-pitch": "development/trials.csv",
    "09-fusion": "x-dev/trials.csv",
    "10-choice": "trials.csv",
    "10-control": "*_trials.csv",
    "10-hybrid": "*_trials.csv",
    "10-residual": "sac_train.csv sac_validation.csv train.csv validation.csv trials.csv v2_fault.csv",
}
# Shadow alternatives/preview failures are not episode terminations.
OPTIONS = {"09-gates":"controls/options.csv", "10-observation":"options.csv"}
NEGATIVES = {"09-gates":"controls/veto.csv reference/veto.csv", "09-pitch":"development/veto.csv"}
SOURCES = {"trial":ARCHIVE, "option":OPTIONS, "veto":NEGATIVES}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write(name, table):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def index(table, *keys):
    output = {}
    for row in table:
        key = tuple(row[k] for k in keys)
        if key in output:
            raise ValueError(f"Duplicate key {keys}: {key}")
        output[key] = row
    return output


def read_archive():
    stops, files = [], []
    for scope, catalogue in SOURCES.items():
        for study, patterns in catalogue.items():
            for pattern in patterns.split():
                paths = sorted((RESULT / f"phase{study}-v1").glob(pattern))
                if not paths:
                    raise FileNotFoundError((study, pattern))
                for path in paths:
                    source = path.relative_to(ROOT).as_posix()
                    freq = Counter()
                    looks = defaultdict(list)
                    lookpath = path.with_name(path.name.replace("trials.csv", "looks.csv"))
                    if lookpath != path and lookpath.exists():
                        for look in rows(lookpath):
                            looks[look["track"], look["status"]].append(look)
                    for n, r in enumerate(rows(path), 1):
                        why = r["status" if scope == "option" and study == "09-gates" else "reason"]
                        freq[why] += 1
                        if why not in STOP:
                            continue
                        evidence = looks[r.get("track"), why]
                        stops.append(dict(study=study, scope=scope, source=source, record=n,
                            seed=r["seed"], group=r.get("group", ""), split=r.get("split", ""),
                            policy=r.get("policy") or r.get("method") or r.get("mode") or r.get("action", ""),
                            variant=r.get("fault") or r.get("mm") or r.get("case", ""), reason=why,
                            initial=r.get("initial", ""), scene=r.get("scene", ""), track=r.get("track", ""),
                            issued_field=r.get("issued", r.get("commands", "")), steps=r.get("steps",""),
                            look_rows=len(evidence) if lookpath != path and lookpath.exists() else "",
                            limiting="|".join(x["limiting"] for x in evidence),
                            estimated_mm="|".join(x["min_mm"] for x in evidence),
                            mask_evidence="9s replay" if study=="09-reflex" and path.parent.name.startswith("final-")
                                          and why=="target_scene" else "unverified"))
                    files.append(dict(study=study, scope=scope, source=source,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=sum(freq.values()),
                        **{k:freq[k] for k in STOP}))
    return files, stops


def histogram(cases):
    summary = {}
    for scope in SOURCES:
        summary[scope] = {}
        for reason in STOP:
            rr = [r for r in cases if r["scope"]==scope and r["reason"]==reason]
            hashes = [r["scene"] for r in rr if r["scene"]]
            summary[scope][reason] = dict(records=len(rr), seed_values=len({r["seed"] for r in rr}),
                scene_values=len(set(hashes)), missing_scene=len(rr)-len(hashes),
                replay_linked=sum(r["mask_evidence"]=="9s replay" for r in rr),
                with_preview=sum(bool(r["limiting"]) for r in rr),
                limiting_links=Counter(r["limiting"] for r in rr if r["limiting"]),
                steps_zero=sum(r["steps"]=="0" for r in rr))
    return summary


def flags(value):
    return set(value.split("|")) if value else set()


def joint_table(rejects):
    """Boolean residual of *observed* flags. No dynamic tracker or policy intervention."""
    all_flags = sorted(set().union(*(flags(r["reject"]) for r in rejects)))
    for n in range(len(all_flags)+1):
        for subset in combinations(all_flags, n):
            dropped = set(subset)
            passed = [r["seed"] for r in rejects if flags(r["reject"]) <= dropped]
            yield dict(removed="|".join(subset), n=n, cases=len(rejects), clear_flags=len(passed),
                       exact_match=sum(flags(r["reject"])==dropped for r in rejects),
                       seeds="|".join(passed))


def shadow_table(ids):
    shadow = index(rows(GATES / "shadow/shadow.csv"), "seed", "rule")
    for rule in sorted({rule for _,rule in shadow}):
        accepted = [r["seed"] for (s,k),r in shadow.items() if k==rule and s in ids and r["approve"]=="1"]
        negatives = [r for (s,k),r in shadow.items() if k==rule and r["case"]!="old"]
        yield dict(rule=rule, flags_cleared=len(accepted), seeds="|".join(sorted(accepted)),
                   control_cases=len(negatives), control_approved=sum(int(r["approve"]) for r in negatives),
                   control_newly_approved=sum(r["approve"]=="1" and shadow[r["seed"], "baseline"]["approve"]=="0"
                                             for r in negatives))


def evidence():
    audit = index(rows(GATES / "pixels/audit.csv"), "seed")
    if len(audit)!=120 or any(x["match"]!="1" for x in audit.values()):
        raise ValueError("Incomplete or inconsistent 9s replay")
    frames = index(rows(GATES / "pixels/frames.csv"), "seed", "view", "frame")
    vis = index(rows(GATES / "pixels/visibility.csv"), "seed", "view", "frame", "name")
    objects, orphans = defaultdict(list), defaultdict(list)
    for target, name in ((objects, "objects"), (orphans, "orphans")):
        for r in rows(GATES / f"pixels/{name}.csv"):
            target[r["seed"], r["view"], r["frame"]].append(r)
    rejected = [r for _, r in sorted(audit.items()) if r["original"]=="target_scene"]
    cases, detail = [], []
    for (seed,), row in sorted(audit.items()):
        if row["initial"]!="scene":
            continue
        views = int(row["views"])
        if row["reject"] != frames[seed,"0","2"]["reject"] or row["bin"]!="clear":
            raise ValueError(seed)
        for view in map(str, range(views)):
            tracks = defaultdict(set)
            for frame in ("0","1","2"):
                key = (seed, view, frame)
                f = frames[key]
                obs, pix = objects[key], orphans[key]
                if len(obs)!=int(f["objects"]) or len(pix)!=int(f["orphan"]):
                    raise ValueError(key)
                for obj in obs:
                    tracks[obj["truth"]].add(obj["track"])
                sample = dict(seed=seed, view=view, frame=frame, flags=f["reject"], destination_result=f["bin"],
                              orphan=len(pix), pixel="|".join(f'{p["x"]},{p["y"]}' for p in pix),
                              depth_mm="|".join(p["delta_mm"] for p in pix),
                              source_body="|".join(p["body"] for p in pix),
                              components=f["components"], masks=len(obs), sample_ms=f["latency_ms"])
                for role, name in (("cube", "block"), ("bin", row["shape"])):
                    matches = [o for o in obs if o["truth"]==name]
                    v = vis[key+(name,)]
                    # truth is the class of largest GT overlap, not an association input.
                    fields = {"matches":len(matches), "arm_occlusion":v["arm_occlusion"],
                              "recognized":v["recognized"], "track_ids_so_far":len(tracks[name])}
                    for field in ("name","p","status","sigma","streak","track","front","error_mm","height",
                                  "x","y","z","pixels","overlap","box"):
                        fields[field] = "|".join(o[field] for o in matches)
                    sample.update({role+"_"+k:value for k,value in fields.items()})
                detail.append(sample)
        first, last = detail[-3*views+2], detail[-1]
        cases.append(dict(seed=seed, group=row["group"], shape=row["shape"], outcome=row["original"] or "recovered",
            initial_flags=row["reject"], views=views, retry_entered=int(views>1), retry_passed=row["recheck"],
            last_flags=last["flags"], per_view=";".join(frames[seed,str(i),"2"]["reject"] or "ready"
                                                        for i in range(views)),
            orphan=first["orphan"], pixel=first["pixel"], source_body=first["source_body"], depth_mm=first["depth_mm"],
            **{k:v for k,v in first.items() if k.startswith(("cube_", "bin_"))}))
    failures = [c for c in cases if c["outcome"]=="target_scene"]
    if len(failures)!=len(rejected):
        raise ValueError("Unmatched rejection")
    return cases, detail, list(joint_table(rejected)), list(shadow_table({r["seed"] for r in rejected}))


def verify_links(stops, cases):
    # Only the four 9r controllers at matching physical initial state have
    # paired replay evidence. A matching seed or a zero-command hash alone is insufficient.
    fixtures = index(rows(GATES/"seeds.csv"), "seed")
    archived = [r for r in stops if r["mask_evidence"]=="9s replay"]
    index(archived, "seed", "policy")
    if Counter(r["seed"] for r in archived) != Counter({r["seed"]:4 for r in cases if r["outcome"]=="target_scene"}):
        raise ValueError("9r independent trial cross-check failed")
    for r in archived:
        fixture = fixtures[r["seed"],]
        if r["steps"]!="0" or any(not r[k] or fixture[k]!=r[k] for k in ("initial","scene","reason")):
            raise ValueError(f'Invalid replay match for {r["track"]}')


def regression(cases):
    """Pair physical 9s outcomes to the failed 9r inputs, never assign shadow outcomes to them."""
    fixtures = index(rows(GATES/"seeds.csv"), "seed")
    ids = {r["seed"] for r in cases if r["outcome"]=="target_scene"}
    trial = index((r for path in sorted(GATES.glob("final-[abc]/trials.csv")) for r in rows(path)
                   if r["seed"] in ids), "seed", "policy")
    if set(trial) != {(s,p) for s in ids for p in "HBCDEFG"}:
        raise ValueError("Incomplete paired regression")
    output = []
    for (s,p),r in sorted(trial.items()):
        if any(r[k]!=fixtures[s,][k] for k in ("scene","initial")):
            raise ValueError(f"Mismatched initial state {s} {p}")
        output.append({k:r[k] for k in ("seed","policy","track","select_ok","steps","failure","reason",
                                         "complete","strict_complete","scene","initial")})
    return output


def timings(detail, paired):
    """Recorded wall-clock intervals overlap. Never subtract them to impute a missing cost."""
    def describe(stage, values):
        x = sorted(map(float, values))
        return dict(stage=stage, n=len(x), median_ms=median(x), p95_ms=x[ceil(.95*len(x))-1])

    yield describe("9s pixels sample", (r["sample_ms"] for r in detail))
    yield describe("9s vision A", (r["ms"] for r in rows(GATES/"vision/matches.csv")
                                   if r["method"]=="A" and r["ms"]))
    yield describe("9s shadow TSS", (r["fusion_ms"] for r in rows(GATES/"shadow/views.csv")
                                     if r["method"]=="TSS"))
    groups = {r["track"]:r["policy"] for r in paired}
    views = defaultdict(list)
    for path in sorted(GATES.glob("final-[abc]/views.csv")):
        for r in rows(path):
            if r["track"] in groups and r["frame"]=="0":
                views[groups[r["track"]]].append(r["ms"])
    for policy, values in sorted(views.items()):
        yield describe("9s regression OBSERVE "+policy, values)


def metrics(cases, detail):
    failures = [c for c in cases if c["outcome"]=="target_scene"]
    return dict(initial_scene=len(cases), retry_entered=sum(r["retry_entered"] for r in cases),
        retry_passed=sum(int(r["retry_passed"]) for r in cases), failures=len(failures),
        flags=Counter(k for r in failures for k in flags(r["initial_flags"])),
        combinations=Counter(r["initial_flags"] for r in failures),
        retry_failures=[r["seed"] for r in failures if r["retry_entered"]],
        sole_single_pixel=sum(r["initial_flags"]=="orphan" and r["orphan"]==1 for r in failures),
        concurrent_single_pixel=sum(r["initial_flags"]!="orphan" and r["orphan"]==1 for r in failures),
        median_sample_ms=median(float(d["sample_ms"]) for d in detail),
        **{role:dict(class_counts=Counter(r[role+"_name"] for r in failures),
                     status_counts=Counter(r[role+"_status"] for r in failures),
                     nonunique_match=sum(r[role+"_matches"]!=1 for r in failures),
                     track_changes=sum(r[role+"_track_ids_so_far"]>1 for r in failures),
                     median_error_mm=median(float(r[role+"_error_mm"]) for r in failures),
                     max_error_mm=max(float(r[role+"_error_mm"]) for r in failures),
                     low_confidence=sum(float(r[role+"_p"])<.75 for r in failures),
                     guard_without_pixel_loss=sum(r[role+"_status"]=="occluded" and
                         float(r[role+"_arm_occlusion"])==0 for r in failures),
                     arm_loss=sum(float(r[role+"_arm_occlusion"])>0 for r in failures))
           for role in ("cube","bin")})


def plot(report, shadow):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    bars = report["combinations"].most_common()
    values = {r["rule"]:r["flags_cleared"] for r in shadow}
    rules = [(k, values[k]) for k in ("no_halo","no_track","no_identity","no_uncertainty","orphan_off","one_pixel")]
    for ax, entries, title, color in zip(axes, (bars, rules),
            ("Concurrent flags at first refusal", "Archived single-rule interventions"), ("#175878","#087e71")):
        rects = ax.barh([k.replace("|"," + ") for k,_ in entries],[v for _,v in entries],height=.58,color=color)
        ax.bar_label(rects,padding=4)
        ax.set_title(title, loc="left",weight="bold",pad=13)
        ax.set_xlim(0, max(max(x for _,x in entries)+2, 4))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Cases" if ax is axes[0] else "First gate cleared in shadow mode")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.invert_yaxis()
    fig.suptitle(f'9y   |   {report["failures"]} historical target_scene stops, no motion issued',fontsize=14)
    fig.savefig(FIG / "target_scene.png", dpi=145)
    plt.close(fig)


def overlap(stops):
    # One terminal code per execution. A paired scene can have different outcomes across runs.
    by_scene = defaultdict(list)
    for r in stops:
        if r["scope"]=="trial" and len(r.get("scene") or "")==64:
            by_scene[r["scene"]].append(r)
    out=[]
    for scene, trials in sorted(by_scene.items()):
        groups=Counter(r["reason"] for r in trials)
        if groups["target_scene"] and (groups["blind_zone"] or groups["blind_sweep"]):
            initial={k:{r["initial"] for r in trials if r["reason"]==k and len(r["initial"])==64} for k in STOP}
            common=initial["target_scene"] & (initial["blind_zone"] | initial["blind_sweep"])
            out.append(dict(scene=scene,seeds="|".join(sorted({r["seed"] for r in trials})),
                            matched_physics=len(common),**{k:groups[k] for k in STOP}))
    return out


def main():
    files, stops = read_archive()
    cases, detail, joint, shadow = evidence()
    verify_links(stops, cases)
    paired = regression(cases)
    overlaps = overlap(stops)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("sources", files), ("stops", stops), ("overlap", overlaps), ("cases", cases), ("frames", detail),
                        ("interactions", joint), ("shadow", shadow), ("regression", paired),
                        ("timings", list(timings(detail, paired)))):
        write(name, table)
    report = dict(archive=histogram(stops), replay=metrics(cases, detail), dispatch=False,
                  regression=dict(pairs=len(paired), reasons=Counter(r["reason"] for r in paired),
                                  complete=sum(int(r["complete"]) for r in paired)))
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    plot(report["replay"], shadow)
    print(json.dumps(report, indent=2))


if __name__=="__main__":
    main()
