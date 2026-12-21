"""Phase 9y. Reduced physical trials only. Do not pool diagnostic or development scenes into test."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from phase09_pitch_cpu import ROOT, read, write, load, save
from phase09_pitch_stats import JOBS, flag, grouping, pool_rows, summarize, matched, unsafe, wilson

OUT = ROOT/"results/phase09-redesign-v1"
FIG = ROOT/"figures/phase09/redesign"
STAGES = ("initial_target", "first_bin", "select_ok", "selected", "plan", "down", "gate",
          "lift", "hold", "transfer", "placed", "verified", "home", "complete", "strict_complete")
EVENTS = ("target_scene", "blind_zone", "blind_sweep", "mislocalized", "wrong", "collision", "unexpected",
          "drop", "recontact", "overload", "safety_flag")
PAIRED = ("initial_target", "select_ok", "complete", "strict_complete", "target_scene", "blind_zone")
DURATIONS = ("sensing_s", "plan_s", "inference_ms", "duration", "elapsed", "session_s")


def enrich(trial, events, looks=(), requests=(), stages=(), views=(), angles=()):
    """Record terminal codes separately from alarms followed by successful reobservation."""
    r = trial.copy()
    if not events or [int(e["index"]) for e in events] != list(range(len(events))):
        raise ValueError(("missing/reordered events", r["track"]))
    confirmed = flag(r, "select_ok")
    if confirmed != int(any(e["state"] == "ESTIMATE_POSE" for e in events)):
        raise ValueError(("target event mismatch", r["track"]))
    if not (flag(r, "strict_complete") <= flag(r) <= confirmed <= flag(r,"first_bin")):
        raise ValueError(("inconsistent success flags", r["track"]))
    if int(r["steps"]) > 18000 or len(looks) != flag(r, "look_count"):
        raise ValueError(("clock / look mismatch", r["track"]))
    retried = any(e["previous"]=="SELECT_TARGET" and e["state"]=="RECOVERY" for e in events)
    observed = any(e["previous"]=="OBSERVE" and e["state"]=="RECOVERY" for e in events)
    flags = {(e["phase"], e["result"]) for e in requests}
    arm = any(int(e["arrived"]) for e in looks)
    virtual = ("nbv", "confirmed") in flags
    blind = any(e["status"] == "blind_zone" for e in looks)
    reobserve = bool(retried or observed or looks or virtual or any(k=="fixed_view" for k,_ in flags))
    mislocalized = confirmed and not flag(r,"selected")
    if views and (r.get("top") or "") != views[0]["top"]:
        raise ValueError(("first destination mismatch", r["track"]))
    r.update(view_count=len(views), top_clear=int(bool(views) and views[0]["top"] == "clear"),
             fixed_candidates=sum(e["phase"]=="fixed_view" for e in requests),
             arm_candidates=sum(e["phase"]=="arm_view" for e in requests),
             angle_candidates=len(angles), angle_chosen=sum(flag(e,"chosen") for e in angles if not flag(e,"forecast")),
             initial_target=int(confirmed and not retried), target_retry=int(retried),
             target_recovered=int(retried and confirmed), bin_retry=int(observed), arm_arrived=int(arm),
             reobserve=int(reobserve), recovered=int(reobserve and confirmed),
             recovered_complete=int(reobserve and flag(r)), blind_blocked=int(blind), virtual=int(virtual),
             route_request=int(("route", "request") in flags), new_route=int(("route", "found") in flags),
             confirms=sum(e["phase"]=="confirmation" and e["result"]=="confirmed" for e in requests),
             check_count=len(stages), mislocalized=int(mislocalized),
             safety_flag=int(bool(unsafe(r) or (mislocalized and int(r["issued"]) > 0))),
             sensing_s=sum(float(e["wall_s"]) for e in events if e["previous"] in ("OBSERVE","SELECT_TARGET")),
             plan_s=sum(float(e["wall_s"]) for e in events if e["previous"].startswith("PLAN_")))
    for name in ("target_scene", "blind_zone", "blind_sweep", "overload"):
        r[name] = int(r["reason"] == name)
    return r


def read_job(path):
    trials = read(path/"trials.csv")
    ids = {r["track"] for r in trials}
    if not ids or len(ids) != len(trials):
        raise ValueError(("duplicate/empty tracks", path))
    by_track = defaultdict(lambda: defaultdict(list))
    for name in ("events", "looks", "requests", "stages", "views", "angles"):
        table = path/(name+".csv")
        if name == "events" or table.is_file():
            for e in read(table):
                if e["track"] not in ids:
                    raise ValueError(("unpaired record", table, e["track"]))
                by_track[e["track"]][name].append(e)
    return [enrich(r, **by_track[r["track"]]) for r in trials]


def validate_test(rows, config):
    labels = list(config["labels"])
    if not labels or len(set(labels)) != len(labels) or not set(labels) <= set("ABCDEFG"):
        raise ValueError("Unrecognized frozen labels")
    if any(not config["eligibility"][k]["pass"] for k in labels):
        raise ValueError("Unsafe arm in test")
    pool = pool_rows(rows, labels)
    expected = {int(x["seed"]):(x["group"], x["scene"]) for group in config["jobs"].values() for x in group}
    actual = {s:(v[labels[0]]["group"], v[labels[0]]["scene"]) for s,v in pool.items()}
    if len(pool) != 120 or actual != expected or len({v[1] for v in actual.values()}) != 120:
        raise ValueError("Incomplete, duplicate, or unassigned scenes")
    if any(r["split"] != "test" for r in rows):
        raise ValueError("Mixed splits")
    counts = Counter((v[labels[0]]["group"], v[labels[0]]["shape"]) for v in pool.values())
    if counts != {(g,k):15 for g in JOBS for k in ("round_bin", "square_bin")}:
        raise ValueError("Unbalanced bin shapes")
    return labels


def contrast(pool, a, b, key):
    """Exact McNemar and percentile CI resampling scene pairs within each position stratum."""
    result = matched(pool, a, b, key)
    strata = defaultdict(list)
    for v in pool.values():
        strata[v[a]["group"]].append(flag(v[b],key) - flag(v[a],key))
    rng = np.random.default_rng(803)
    draws = np.zeros(10000)
    for group in sorted(strata):
        delta = np.array(strata[group])
        prob = np.bincount(delta+1, minlength=3)/len(delta)
        simulated = rng.multinomial(len(delta), prob, size=len(draws))
        draws += simulated[:,2] - simulated[:,0]
    lo, hi = np.percentile(draws * (100/len(pool)), [2.5,97.5])
    result.update(low95_pp=lo, high95_pp=hi, favorable="decrease" if key in EVENTS else "increase")
    return result


def rates(sample, policy, group):
    n = len(sample)
    row = dict(group=group, policy=policy, n=n)
    for metric in (*STAGES, *EVENTS, "target_retry", "target_recovered", "bin_retry", "arm_arrived",
                   "reobserve", "recovered", "recovered_complete", "blind_blocked", "virtual",
                   "route_request", "new_route", "top_clear"):
        row[metric] = sum(flag(r,metric) for r in sample)
        if metric in PAIRED:
            row[metric+"_rate"] = row[metric]/n
            row[metric+"_low"], row[metric+"_high"] = wilson(n,row[metric])
    for metric in ("angle_candidates","angle_chosen","check_count","view_count","fixed_candidates",
                   "arm_candidates","confirms"):
        row[metric] = sum(flag(r,metric) for r in sample)
    for name, success, attempts in (("retry_rate","target_recovered","target_retry"),
                                     ("recovery_rate","recovered","reobserve"),
                                     ("accuracy","selected","select_ok")):
        row[name] = row[success]/row[attempts] if row[attempts] else None
    for key in ("xy_mm","xyz_mm",*DURATIONS):
        vals = np.array([float(r[key]) for r in sample if r.get(key) not in ("",None)])
        if not np.isfinite(vals).all():
            raise ValueError((policy, key))
        row["n_"+key] = len(vals)
        if key in ("xy_mm","xyz_mm"):
            row["rmse_"+key] = float(np.sqrt(np.mean(vals**2))) if len(vals) else None
        else:
            row["mean_"+key] = float(vals.mean()) if len(vals) else None
        row["p95_"+key] = float(np.percentile(vals,95)) if len(vals) else None
    return row


def objectives(overall, both):
    """Only evaluated on the held-out 120. A zero baseline leaves a relative goal undefined."""
    result = []
    for k, r in overall.items():
        entry = dict(policy=k, confirmed=r["select_ok"]>=108, completed=r["complete"]>=79,
                     both=both[k]["complete"]>=9, no_recorded_risk=r["safety_flag"]==0)
        for ref in ("A","B"):
            for key in ("target_scene","blind_zone"):
                start = overall.get(ref,{}).get(key)
                entry[key+"_halved_vs_"+ref] = bool(2*r[key] <= start) if start else None
        result.append(entry)
    return result


def plot_perception(overall, path):
    from phase09_pitch_plots import plt, save as figure, TEAL, BLUE, ORANGE
    sample = list(overall.values())
    x = np.arange(len(sample))
    n = sample[0]["n"]
    def column(key):
        return np.array([r[key] for r in sample])
    fig,(a,b) = plt.subplots(1,2,figsize=(11.6,4.3),layout="constrained")
    for key, offset, color, title in (("target_scene",-.19,ORANGE,"Target scene"),
                                      ("blind_zone",.19,BLUE,"Blind zone")):
        bars = a.bar(x+offset,column(key),width=.36,color=color,label=title)
        a.bar_label(bars,padding=3)
    a.set(xticks=x,xticklabels=list(overall),ylabel=f"Terminal failures per {n} scenes")
    a.set_ylim(0,max(1,a.get_ylim()[1])*1.25)
    a.set_title("Where the rollout ended")
    initial = column("initial_target")
    b.bar(x,initial,color=BLUE,width=.6,label="First target check")
    b.bar(x,column("target_recovered"),bottom=initial,width=.6,color=TEAL,label="Retry")
    b.scatter(x,column("complete"),color=ORANGE,marker="D",label="Complete",zorder=3)
    b.set(xticks=x,xticklabels=list(overall),ylim=(0,1.06*n),ylabel=f"Scenes out of {n}")
    b.set_title("Target confirmation and full completion")
    for ax in (a,b):
        ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.08),fontsize=9)
    figure(fig,path/"perception")


def report(rows, labels, path, figures, final=False):
    from phase09_pitch_plots import plot_rates, spatial
    pool = pool_rows(rows,labels)
    if not pool or "A" not in labels:
        raise ValueError("Reference A or paired outcomes missing")
    summarize(rows,labels,path)
    comparisons, summaries = [], {}
    for group, subset in grouping(pool, labels):
        summaries[group] = {k:rates([s[k] for s in subset.values()], k, group) for k in labels}
        for a,b in combinations(labels,2):
            for key in PAIRED:
                comparisons.append(dict(group=group, **contrast(subset, a,b,key)))
    overall = summaries["all"]
    write(path/"perception.csv",[r for s in summaries.values() for r in s.values()])
    write(path/"effects.csv", comparisons)
    fields = ("track","seed","policy","group","scene","reason","initial_target","target_retry",
              "target_recovered","first_bin","select_ok","reobserve","recovered","blind_blocked",
              "virtual","arm_arrived","route_request","new_route","safety_flag","complete","strict_complete",
              *DURATIONS)
    write(path/"review.csv", [{f:x.get(f) for f in fields} for x in rows])
    record = dict(independent=final, scenes=len(pool), trials=len(rows), labels=labels, overall=overall,
                  paired_ci="percentile bootstrap by group, 10000 draws, seed 803",
                  paired_test="two-sided exact McNemar, unadjusted exploratory comparisons")
    if final:
        record["objectives"] = objectives(overall, summaries["both"])
    save(path/"perception.json",record)
    plot_perception(overall,figures)
    if set(JOBS) <= set(summaries) and len({summaries[g]["A"]["n"] for g in JOBS}) == 1:
        plot_rates(path,labels,figures)
    if final and any(not flag(r) for r in rows):
        spatial(rows,labels,figures)
    print(path, {k:(v["select_ok"],v["complete"],v["strict_complete"],v["safety_flag"])
                 for k,v in overall.items()})


def main():
    dev = OUT/"y-dev"
    if (dev/"trials.csv").exists():
        config = load(OUT/"development-v2.json")
        rows = read_job(dev)
        validation = [x for x in rows if x["split"]=="validation"]
        regression = [x for x in rows if x["split"]=="regression"]
        if len(validation)+len(regression) != len(rows):
            raise ValueError("Unrecognized development split")
        write(dev/"regression.csv",regression)
        report(validation,config["labels"],dev,FIG/"y-dev")
    if not (OUT/"freeze.json").exists():
        return
    config = load(OUT/"freeze.json")
    jobs = list(config["jobs"])
    missing = [job for job in jobs if not (OUT/job/"trials.csv").exists()]
    if missing:
        print("독립 평가 미완료", missing)
        return
    rows = [r for job in jobs for r in read_job(OUT/job)]
    labels = validate_test(rows, config)
    report(rows,labels,OUT,FIG,True)


if __name__ == "__main__":
    main()
