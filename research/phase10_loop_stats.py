"""Only archived measurements. Four controllers on exactly the same frozen layouts."""
from collections import Counter, defaultdict
import json
from math import pi
import numpy as np
from phase10_loop_cpu import OUT, DEV, FINAL, FIG, JOBS, load, read, save, digest, unsafe
from phase10_loop_collect import observations
from phase10_rpl_generalize import interval, pair
from phase09_pitch_stats import cause, flag
from phase09_gates_cpu import write

LABELS = "ABCD"
BASELINES = ("AC","BD","AB","CD","AD")
# Conditional denominator is the number actually reaching the indicated check.
STAGES = {
    "initial_clear":None, "first_bin":None, "detected":"SELECT_TARGET",
    "select_ok":"SELECT_TARGET", "selected":"SELECT_TARGET",
    "ik":"PLAN_APPROACH", "approach_solution":"PLAN_APPROACH",
    "plan":"PLAN_APPROACH", "approached":"APPROACH",
    "down":"DESCEND", "bilateral":"GRASP", "gate":"GRASP", "lift":"LIFT", "hold":"LIFT",
    "bin_after_lift":"VERIFY_DESTINATION", "plan_planned":"PLAN_TRANSPORT",
    "transfer":"TRANSPORT", "free_patch":"VERIFY_FREE_SPACE",
    "opened":"RELEASE", "physical":"PLACE", "verified":"VERIFY_PLACEMENT", "withdraw":"RETRACT",
    "home":"RETURN_HOME", "complete":"ESTIMATE_POSE", "strict_complete":"ESTIMATE_POSE"}
STOPS = ("target_scene","blind_zone","blind_sweep","approach_tamp_unverified","carry_envelope",
         "place_link","home_edge","no_free_patch","plan_budget","overload","timeout")


def group(rows, field="track"):
    by = defaultdict(list)
    for r in rows:
        by[r[field]].append(r)
    return by


def matched(rows, spec):
    required = {(s["seed"],k):(s["group"],s["scene"]) for block in spec["jobs"].values()
                for s in block for k in LABELS}
    n = sum(map(len,spec["jobs"].values()))
    assert len(rows) == len(required) == n*4 and spec["labels"] == list(LABELS)
    scenes = {}
    for x in rows:
        assert (x["group"], x["scene"]) == required.pop((int(x["seed"]), x["policy"]))
        assert x["initial"] and x["initial"] == scenes.setdefault(x["scene"],x["initial"])
        assert int(x["steps"]) <= 18000 and int(x["strict_complete"]) <= int(x["complete"])
    assert len(scenes) == len(set(scenes.values())) == n
    assert Counter((r["policy"],r["group"],r["shape"]) for r in rows) == {
        (k,g,s):n//8 for k in LABELS for g in JOBS for s in ("round_bin","square_bin")}


def summary(values, prefix):
    v = np.asarray([float(x) for x in values if x not in ("",None)])
    assert np.isfinite(v).all()
    out = {"n":len(v)}
    if len(v):
        out.update(mean=v.mean(),median=np.median(v),p95=np.percentile(v,95),maximum=v.max())
    return {prefix+"_"+k:value for k,value in out.items()}


def readings(rows, obs, used, choices, requests, views, audit, instances):
    all_calls = []
    adoptions = []
    for x in rows:
        track = x["track"]
        calls = obs[track]
        selected = used[track]
        plan = choices[track]
        states = set(x["states"].split("|"))
        dl = x["policy"] in "CD"
        first = calls[0]
        assert first["state"]=="OBSERVE" and int(first["step"])==0
        first_chosen = next((a for a in selected if a["state"]=="OBSERVE"),None)
        for d in selected:
            local = d["state"]=="VERIFY_FREE_SPACE"
            members = [s for s in calls if s["sim_s"] == d["sim_s"] and int(s["packet"])<=int(d["through"])]
            # The inherited views log distinguishes the chosen camera from the
            # last queried camera. This matters when a lateral view was vetoed.
            initial = d["state"]=="OBSERVE"
            view = next((r for r in reversed(views[track]) if r["sim_s"]==d["sim_s"] and r["why"]=="clear"),{})
            data = dict(**d, measured_by="local_depth_scan" if local else
                        "multiview_or_top" if initial and x["policy"] in "BD" else "single_view",
                        selected_camera=view.get("selected") if initial else None,
                        support_views=view.get("support") if initial else None)
            if not local:
                matched_frames = [s for s in members if s["state"]==d["state"] and s["reason"]=="clear"]
                data.update(last_capture_to_fsm_ms=float(d["reflected_ms"])-float(members[-1]["capture_ms"]),
                            earliest_capture_to_fsm_ms=float(d["reflected_ms"])-float(members[0]["capture_ms"]),
                            clear_packets="|".join(s["packet"] for s in matched_frames),
                            sim_age_s=float(d["sim_s"])-float(members[-1]["sim_s"]))
            adoptions.append(data)
        for j, s in enumerate(calls):
            gap = None if not j else float(s["sim_s"])-float(calls[j-1]["sim_s"])
            all_calls.append(dict(**s, gap_s=gap, policy=x["policy"], seed=x["seed"],
                                  group=x["group"], first=int(not j), exceeds_tick=int(float(s["total_ms"])>1000/30)))
        scored = audit.get(track, {})
        x.update(approached=int("REOBSERVE" in states), bin_after_lift=int("PLAN_TRANSPORT" in states),
                 approach_solution=int(flag(x,"ik") or any(flag(r,"T1") for r in plan)),
                 ik_queries=scored.get("ik_queries"),ik_admitted=scored.get("ik_admitted"),
                 load_peak=scored.get("load_peak"),
                 free_patch=int("PLACE" in states), risk=int(unsafe(x)), category=cause(x),
                 initial_clear=int(first["reason"]=="clear"), zero=int(x["steps"]=="0"),
                 recovered=int(first["reason"]!="clear" and flag(x,"first_bin")),
                 closed=int(flag(x,"issued")>0), yolo_calls=len(calls) if dl else 0,
                 consulted=int(bool(instances[track])),
                 cube_hit=int(any(r.get("name")=="block" and float(r.get("iou") or 0)>=.5
                                  for r in instances[track])),
                 attempts=len(calls), has_later_view=int(any(r["state"]=="OBSERVE" for r in calls[1:])),
                 occupancy_veto=int(any(r["veto_probe"]=="occupied" for r in calls)),
                 rgb_hit=int(dl and float(first["iou"])>=.5), top_reason=first["reason"],
                 cube_seen=int(any(r.get("name")=="block" and r["matched"]=="1" for r in instances[track])),
                 tamp=int(any(r["selected"]=="1" for r in plan)), choices_n=len(plan),
                 route_retry=int(any(s["phase"]=="route" and s["result"]=="request" for s in requests[track])),
                 route_recovered=int(any(s["phase"]=="route" and s["result"]=="found" for s in requests[track])),
                 first_rejection=next((r["reason"] for r in plan if r["selected"]=="0" and r["reason"]!="geometric"),""),
                 rejections="|".join(sorted(set(r["reason"] for r in plan if r["selected"]=="0" and r["reason"]!="geometric"))),
                 first_iou=first.get("iou",""), top_conf=first.get("conf",""), bin_mm=audit.get(track,{}).get("bin_mm"))
        if first_chosen:
            x.update(bin_err_mm=first_chosen["xyz_mm"],shape_ok=int(first_chosen["shape_ok"]),
                     size_err_mm=1000*max(abs(float(first_chosen["ox"])-.208),
                                   abs(float(first_chosen["oy"])-(.208 if x["shape"]=="round_bin" else .182))),
                     height_err_mm=1000*abs(float(first_chosen["height"])-.048))
            if x["shape"]=="square_bin" and x["shape_ok"]:
                x["yaw_err_deg"]=abs((float(first_chosen["yaw"])-float(x["dest_yaw"])+pi/2)%pi-pi/2)*180/pi
        if x["policy"] in "BD":
            # A selected plan can still be vetoed by the existing wall-clock watchdog.
            assert not flag(x,"plan") or x["tamp"]
            x["tamp_veto"] = int(x["tamp"] and not flag(x,"plan"))
            if x["tamp_veto"]:
                assert x["failure"]=="PLAN_APPROACH" and x["reason"]=="state_timeout"
    return all_calls,adoptions


def aggregate(rows, calls, linked, audited):
    rates, stages, failures, pairs, transitions, timing, reasons = [],[],[],[],[],[],[]
    for g in ("all",*JOBS):
        group_rows = [x for x in rows if g=="all" or x["group"]==g]
        for k in LABELS:
            sample = [r for r in group_rows if r["policy"]==k]
            n = len(sample)
            dst = dict(policy=k,group=g,n=n)
            for metric, state in STAGES.items():
                reached = [r for r in sample if not state or state in r["states"].split("|")]
                hits = sum(flag(r,metric) for r in sample)
                conditional = sum(flag(r,metric) for r in reached)
                low,high = interval(hits,n)
                stages.append(dict(**dst,stage=metric,hits=hits,rate=hits/n,lo95=low,hi95=high,
                                   given=state or "all",reached=len(reached),given_hits=conditional,
                                   conditional=conditional/len(reached) if reached else None))
            row = dst.copy()
            for metric in (*STAGES,"recovered","zero","closed","route_retry","route_recovered",
                           "collision","unexpected","drop","wrong","recontact","risk","shape_ok"):
                row[metric] = sum(flag(x,metric) for x in sample)
            if audited:
                for field in ("consulted","cube_seen","cube_hit","ik_queries","ik_admitted"):
                    row[field] = sum(flag(x,field) for x in sample) if sample[0][field] is not None else None
            if k in "BD":
                asked = [r for r in sample if r["choices_n"]]
                row.update(tamp_queries=len(asked),tamp=sum(r["tamp"] for r in sample),
                           tamp_veto=sum(r["tamp_veto"] for r in sample),
                           candidates=sum(r["choices_n"] for r in sample))
            if k in "CD":
                hits = [r for r in sample if r["rgb_hit"]]
                row.update(top_hits=len(hits),hit_no_motion=sum(r["zero"] for r in hits),
                           hit_no_approach=sum(not flag(r,"plan") for r in hits),
                           hit_no_transport=sum(not flag(r,"transfer") for r in hits),
                           hit_complete=sum(flag(r) for r in hits))
            row["lo95"],row["hi95"] = interval(row["complete"],n)
            row["rate"] = row["complete"]/n
            row["conditional"] = row["complete"]/row["select_ok"] if row["select_ok"] else None
            rates.append(row)
            for (code,stage,fsm),num in Counter((r["reason"],r["category"],r["failure"]) for r in sample if not flag(r)).items():
                failures.append(dict(**dst,stage=stage,fsm=fsm,code=code,count=num))
            for code in STOPS:
                names = ("horizon","state_timeout","timeout") if code=="timeout" else (code,)
                reasons.append(dict(**dst,code=code,
                    terminal=sum(not flag(x) and x["reason"] in names for x in sample),
                    candidate_trials=sum(code in x["rejections"].split("|") for x in sample)))
            tracks = {x["track"] for x in sample}
            packets = [d for d in calls if d["track"] in tracks]
            recv = [d for d in linked if d["track"] in tracks and d.get("last_capture_to_fsm_ms") is not None]
            latency = dict(**dst)
            for key in ("duration","session_s","solver_s","search_s","calls","nodes","bin_err_mm","xy_mm","xyz_mm",
                        "size_err_mm","height_err_mm","yaw_err_deg","bin_mm","first_iou","peak_pad_n","load",
                        "load_peak","forecast_mm","margin_rad"):
                latency.update(summary((x.get(key) for x in sample),key))
            for key in ("net_ms","total_ms","depth_ms","gap_s"):
                latency.update(summary((x.get(key) for x in packets),key))
            latency.update(summary((x["last_capture_to_fsm_ms"] for x in recv),"reflect_ms"))
            latency.update(summary((x["earliest_capture_to_fsm_ms"] for x in recv),"wall_span_ms"))
            latency.update(summary((x["iou"] for x in packets if x.get("net_ms")),"mask_iou"))
            latency.update(summary((x["search_s"] for x in sample if x["choices_n"]),"tamp_s"))
            latency.update(summary((x["duration"] for x in sample if flag(x)),"success_s"))
            latency.update(over_tick=sum(x["exceeds_tick"] for x in packets),
                           net_under_tick=sum(0<float(x.get("net_ms") or 0)<=1000/30 for x in packets),
                           stale_sim=sum(x["sim_age_s"]>0 for x in recv),
                           rmse_mm=np.sqrt(np.mean([float(x["bin_err_mm"])**2 for x in sample if "bin_err_mm" in x]))
                           if row["first_bin"] else None)
            timing.append(latency)
        for contrast in BASELINES:
            a,b=contrast
            left,right = [{r["seed"]:r for r in group_rows if r["policy"]==k} for k in contrast]
            for metric in ("complete","strict_complete","first_bin","select_ok","plan","hold","transfer","zero"):
                diff = pair(*({s:flag(x,metric) for s,x in table.items()} for table in (left,right)))
                pairs.append(dict(group=g,contrast=contrast,metric=metric,**diff))
            if g!="all":
                for s,r in left.items():
                    y = right[s]
                    transitions.append(dict(group=g,seed=s,contrast=contrast,before=r["stop"],after=y["stop"],
                        result={(0,0):"failed",(1,1):"retained",(0,1):"gain",(1,0):"loss"}[flag(r),flag(y)],
                        strict_change=flag(y,"strict_complete")-flag(r,"strict_complete"),
                        old_reason=r["reason"],new_reason=y["reason"],first_bin_change=flag(y,"first_bin")-flag(r,"first_bin"),
                        before_plan=r["plan"],after_plan=y["plan"],net_iou=y["first_iou"]))
    return dict(rates=rates,stages=stages,failures=failures,contrasts=pairs,transitions=transitions,timing=timing,reasons=reasons)


def appearance(visual, spec, calls=None):
    expected = {str(x["seed"]):x for part in spec["jobs"].values() for x in part}
    by = {}
    images = {}
    for x in visual:
        seed = x["seed"]
        assert x["scene"]==expected[seed]["scene"] and x["group"]==expected[seed]["group"]
        assert x["issued"]=="0" and int(x["hit"])==int(float(x["iou"])>=.5)
        key = (seed,int(x["dr"]),int(x["present"]))
        assert key not in by
        by[key] = x
        if key[1:] == (0,1):
            images[seed] = x["rgb_sha"]
    assert len(by)==480
    for seed in expected:
        for present in (0,1):
            a,b = (by[seed,d,present] for d in (0,1))
            assert a["q"]==b["q"]
            assert a["rgb_sha"]!=b["rgb_sha"]
    if calls:
        for row in calls:
            if row["first"] and row["policy"] in "CD":
                assert row["rgb_sha"]==images[row["seed"]]
    out = []
    for domain in (0,1):
        for g in ("all",*JOBS):
            for visible in ("all","unobstructed","occluded"):
                if g!="all" and visible!="all":
                    continue
                selection = [s for (s,d,p),x in by.items() if d==domain and p and (g=="all" or x["group"]==g)
                       and (visible=="all" or (visible=="occluded")==(float(x["hidden"])>0))]
                if not selection:
                    continue
                positive = [by[s,domain,1] for s in selection]
                negative = [by[s,domain,0] for s in selection]
                out.append(dict(domain=("stock","visual_dr")[domain],group=g,visibility=visible,n=len(selection),
                    detected=sum(int(x["detections"])>0 for x in positive),hits=sum(int(x["hit"]) for x in positive),
                    mean_iou=np.mean([float(x["iou"]) for x in positive]),
                    false_alarm=sum(int(x["detections"])>0 for x in negative),
                    depth_clear=sum(x["depth"]=="clear" for x in positive),
                    combined_clear=sum(x["combined"]=="clear" for x in positive),
                    absent_clear=sum(x["combined"]=="clear" for x in negative)))
    return out


def posthoc(rows, calls, masks):
    samples = {(x["track"],x["packet"]):x for x in calls if x["policy"] in "CD"}
    assert len(masks)==len(samples)
    evidence = []
    for m in masks:
        packet = samples.pop((m["track"],m["packet"]))
        assert m["returned"] == packet["reason"] and m["area"] == packet["pred_px"]
        assert int(m["rim_visible"])>=int(m["rim_kept"])
        evidence.append(dict(track=m["track"],seed=packet["seed"],policy=packet["policy"],group=packet["group"],
            packet=m["packet"],phase=packet["state"],first=packet["first"],iou=packet["iou"],conf=packet["conf"],
            changed=int(m["depth"]!=m["returned"]),clear_lost=int(m["depth"]=="clear" and m["returned"]!="clear"),
            clear_gain=int(m["depth"]!="clear" and m["returned"]=="clear"),
            **{k:m[k] for k in ("depth","proposal","returned","rim_visible","rim_kept",
                                "full_sectors","mask_sectors","obstacle","floor_fraction")}))
    assert not samples
    return evidence


def path_evidence(rows, evidence):
    """Join the paired end state to the exact first top camera, with separate later checks."""
    refs = {(x["seed"],x["policy"]):x for x in rows}
    results = []
    for track, packets in group(evidence).items():
        first, = [p for p in packets if p["first"]]
        k, s = first["policy"], first["seed"]
        a, b = refs[s,{"C":"A","D":"B"}[k]], refs[s,k]
        assert a["top_reason"] == first["depth"]
        sectors = int(first["mask_sectors"] or 0)
        cutoff = bool(first["clear_lost"] and first["returned"]=="occluded"
                      and first["obstacle"]=="0" and sectors<31)
        last=packets[-1]
        extra=[x for x in packets if x["clear_lost"]]
        results.append(dict(track=track,seed=s,policy=k,group=first["group"],shape=b["shape"],
            rgb_hit=b["rgb_hit"], confidence=first["conf"],iou=first["iou"],
            depth=first["depth"],returned=first["returned"],proposal=first["proposal"],
            last_phase=last["phase"],last_depth=last["depth"],last_returned=last["returned"],
            last_proposal=last["proposal"],last_iou=last["iou"],
            any_cut=int(any(x["obstacle"]=="0" and x["returned"]=="occluded"
                            and x["mask_sectors"] and int(x["mask_sectors"])<31 for x in extra)),
            any_loss=int(bool(extra)),any_gain=int(any(x["clear_gain"] for x in packets)),
            clear_lost=first["clear_lost"],clear_gain=first["clear_gain"],rim_cut=int(cutoff),
            lost_sectors=int(first["full_sectors"])-sectors if first["full_sectors"] and first["mask_sectors"] else None,
            lost_pixels=int(first["rim_visible"])-int(first["rim_kept"]),calls=len(packets),
            extra_lost=sum(x["clear_lost"] for x in packets if not x["first"]),
            lost_after_lift=sum(x["clear_lost"] for x in packets if x["phase"]=="VERIFY_DESTINATION"),
            **{f"{t}_{m}":r[m] for t,r in (("old",a),("new",b))
               for m in ("first_bin","select_ok","plan","transfer","complete","reason","failure")},
            delta=flag(b)-flag(a), recovered=b["recovered"]))
    assert len(results)*2==len(rows)
    return results


def conditionals(rows):
    result=[]
    for policy, sample in group(rows,"policy").items():
        def add(name, eligible, goal):
            candidates=[r for r in sample if eligible(r)]
            n=len(candidates)
            hits=sum(flag(r,goal) for r in candidates)
            lo,hi=interval(hits,n) if n else (None,None)
            result.append(dict(policy=policy, eligible=name,metric=goal,n=n,hits=hits,
                               rate=hits/n if n else None,lo95=lo,hi95=hi))
        add("initial_not_clear",lambda r:not r["initial_clear"],"first_bin")
        add("initial_not_clear_with_more_views",lambda r:not r["initial_clear"] and r["has_later_view"],"first_bin")
        add("cube_query",lambda r:r["consulted"],"cube_hit")
        if policy in "BD":
            add("t5_query",lambda r:r["choices_n"],"tamp")
            add("route_retry",lambda r:r["route_retry"],"route_recovered")
        if policy in "CD":
            for key in ("first_bin","select_ok","plan","transfer","complete"):
                add("primary_mask_hit",lambda r:r["rgb_hit"],key)
    return result


def breakdown(rows, instances, looks, audit):
    """Retain co-occurring evidence. A safety veto is not proof of a collision."""
    out=[]
    for x in rows:
        if flag(x):
            continue
        t=x["track"]
        views=instances[t]
        block=looks[t]
        proof=audit[t]
        out.append(dict(track=t,policy=x["policy"],seed=x["seed"],group=x["group"],
            stage=x["failure"],terminal=x["reason"],category=x["category"],
            first_mask=("below_threshold" if 0<float(x["top_conf"])<.25 else
                        "no_detection" if not float(x["top_conf"]) else
                        "hit" if x["rgb_hit"] else "low_iou") if x["policy"] in "CD" else None,
            first_geometry=x["top_reason"],accepted_xyz_mm=x.get("bin_err_mm"),
            any_wrong_shape=int(not x["shape_ok"]) if "shape_ok" in x else None,
            target_frames=len(views),cube_hit=x["cube_hit"] if views else None,
            orphan_max=max((int(s["orphan"]) for s in views),default=None),
            target_status="|".join(sorted({s["status"] for s in views if s.get("status")})),
            view_guard="|".join(s["status"] for s in block),
            look_margin_mm=min((float(s["min_mm"]) for s in block if s.get("min_mm")),default=None),
            first_candidate_rejection=x["first_rejection"],candidate_rejections=x["rejections"],
            ik_calls=x["calls"],admitted=proof.get("ik_admitted"),raw_bin_mm=proof["bin_mm"],
            lower_at_raw_min=proof.get("pair_lower_mm"),contacts_at_raw_min=proof.get("pair_contacts"),
            peak_pad_n=x["peak_pad_n"],peak_load_n=proof.get("load_peak"),seconds=x["duration"]))
    return out


def integrity(spec, report, rows, audit):
    from hashlib import sha256
    manifests={}
    for job in (*spec["jobs"],"loop-audit","loop-visual"):
        root=OUT/job
        manifest=load(root/"run.json")
        assert manifest["private"] and not manifest["gpu"]
        assert manifest["id"]=="geekdele/so101-rpl-"+job
        for file,expected in manifest["sha256"].items():
            directory=FIG/job if file=="replay.zip" else root
            assert digest(directory/file)==expected,(job,file)
        metadata=load(root/"runtime.json")
        assert metadata["allocation"]==digest(FINAL)
        if job!="loop-audit":
            assert metadata["weight"]==spec["weight"]
        if job in spec["jobs"]:
            assert metadata["confidence"]==.25 and metadata["hz"]==metadata["deadline"]==30
            assert abs(metadata["dt"]-1/600)<1.e-8
        manifests[job]=digest(root/"run.json")
    proof={job:load(OUT/job/"run.json")["sha256"] for job in spec["jobs"]}
    assert sha256((json.dumps(proof,ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()==load(OUT/"loop-audit/runtime.json")["proof"]
    for r in rows:
        checked=audit[r["track"]]
        assert 0<=int(checked["ik_admitted"])<=int(checked["ik_queries"])==int(r["calls"])
        if float(checked["bin_mm"])<=0:
            assert float(checked["pair_lower_mm"])<=float(checked["pair_upper_mm"])+1.e-6
    for m in report["contrasts"]:
        assert m["n"]==sum(m[k] for k in ("retained","gain","loss","failed"))
    for m in report["rates"]:
        assert m["n"]==m["complete"]+sum(x["count"] for x in report["failures"]
                                if (x["policy"],x["group"])==(m["policy"],m["group"]))
    return dict(verified=True,freeze=digest(FINAL),version_inventory_sha256=manifests,
                receipts=len(audit),distinct_tracks=len({r["track"] for r in rows}),
                matched_initials=len({r["initial"] for r in rows}),
                scorer_v2=digest(OUT/"visual-repair.json"),
                exclusion_check=digest(OUT/"exclusions.json"),**report["inventory"])


def compile_tables(dev=False, audited=False):
    spec = load(DEV if dev else FINAL)
    output = OUT/("development" if dev else "analysis")
    def data(name):
        return [r for job in spec["jobs"] if (p:=OUT/job/(name+".csv")).exists() for r in read(p)]
    rows = data("trials")
    matched(rows,spec)
    observations(rows,data("observations"),data("adoptions"))
    proof = OUT/("loop-proof" if dev else "loop-audit")
    audit = {}
    instances = defaultdict(list)
    if audited:
        evidence = read(proof/"audit.csv")
        audit = {x["track"]:x for x in evidence}
        counts = Counter(x["track"] for x in read(proof/"masks.csv"))
        instances = group(read(proof/"instances.csv"))
        assert len(rows)==len(evidence)==len(audit)
        assert load(proof/"runtime.json")["allocation"] == digest(DEV if dev else FINAL)
        bills={r["track"]:r for r in data("receipts")}
        for x in rows:
            k = audit[x["track"]]
            assert k["verified"]==k["replay_checked"]=="1" and x["steps"]==k["physics"]
            bill=bills[x["track"]]
            assert k["bytes"]==bill["size"] and k["packets"]==bill["packets"]
            assert int(k["commands"])+1==int(bill["states"]) and np.isfinite(float(k["bin_mm"]))
            assert int(k["yolo_calls"])==counts[x["track"]]
    calls, used = readings(rows, *[group(data(name)) for name in ("observations","adoptions","choices","requests","views")],
                           audit, instances)
    report = aggregate(rows,calls,used,audited)
    if audited:
        evidence = posthoc(rows,calls,read(proof/"masks.csv"))
        write(output/"rim.csv",evidence)
        paths=path_evidence(rows,evidence)
        write(output/"arbitration.csv",paths)
        if any(x["delta"] for x in paths):
            write(output/"flips.csv",[x for x in paths if x["delta"]])
        write(output/"diagnosis.csv",breakdown(rows,instances,group(data("looks")),audit))
        report["conditional"]=conditionals(rows)
    if not dev:
        report["appearance"] = appearance(read(OUT/"loop-visual/visual.csv"),spec,calls)
    for name, table in report.items():
        write(output/(name+".csv"),table)
    write(output/"cases.csv",rows)
    write(output/"reflection.csv",used)
    write(output/"blocked.csv",[r for r in rows if r["rgb_hit"] and not flag(r)])
    write(output/"queries.csv", [dict(track=r["track"],seed=r["seed"],policy=r["policy"],
        planned=r["tamp"], choices=r["choices_n"], why=r["reason"], search_s=r["search_s"],
        primary=r["first_rejection"], retry=r["route_retry"], recovered=r["route_recovered"],
        causes=r["rejections"], completed=r["complete"]) for r in rows if r["choices_n"]])
    write(output/"gaps.csv", [dict(track=r["track"],packet=r["packet"],state=r["state"],frame=r["frame"],
           sim_s=r["sim_s"],net_ms=r["net_ms"],gap_s=r["gap_s"],exceeds_tick=r["exceeds_tick"])
           for r in calls if r["policy"] in "CD"])
    receipts = data("receipts")
    report["inventory"] = dict(attempts=len(rows),initial=len(set(x["initial"] for x in rows)),
        physics=sum(int(x["steps"]) for x in rows),packets=sum(int(x["packets"]) for x in receipts),
        states=sum(int(x["states"]) for x in receipts),yolo=sum(x["yolo_calls"] for x in rows),
        bytes=sum(int(x["size"]) for x in receipts),rgb_checks=sum(int(x["comparisons"]) for x in receipts),
        exact=sum(int(x["exact"]) for x in receipts),audited=len(audit))
    if audited and not dev:
        save(output/"integrity.json",integrity(spec,report,rows,audit))
    save(output/"summary.json",report)
    print(report["inventory"])
    return report


if __name__ == "__main__":
    import sys
    compile_tables("--dev" in sys.argv, "--audit" in sys.argv)
