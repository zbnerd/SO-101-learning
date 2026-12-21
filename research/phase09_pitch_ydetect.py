"""9y-d/f/i. HOME diagnostic. No rollout, dispatch, training or motion policy imports here."""
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
import json
import os

import numpy as np

from phase09_detection import iou

WINDOWS = (3, 5, 10, 15)
METHODS = ("last", "ema", "kalman", "bayes", "confidence", "multiview")


def cube(items):
    found = [x for x in items if x.class_name == "block"]
    return found[0] if len(found) == 1 else None


def track(history, fused):
    """Static scene. Drop history on ID change, ambiguity, missing evidence or 15 mm innovation."""
    obs = [cube(items) for items in history]
    ids = [x.object_id for x in obs if x is not None]
    changes = sum(i != j for i, j in zip(ids, ids[1:]))
    tail = []
    for x in reversed(obs):
        if x is None or (tail and (x.object_id != tail[-1].object_id
                                  or np.linalg.norm(x.position-tail[-1].position) > .015)):
            break
        tail.append(x)
    points = dict.fromkeys(METHODS)
    if tail:
        tail.reverse()
        measurements = np.array([x.position for x in tail])
        weights = np.array([x.confidence for x in tail])
        precision = 1 / np.square([max(.15, x.uncertainty_mm or 10.) for x in tail])
        ema = kf = measurements[0]
        variance = 4.
        for m in measurements[1:]:
            ema = .5*ema + .5*m
            variance += .25
            k = variance / (variance+4)
            kf = kf + k*(m-kf)
            variance *= 1-k
        points.update(last=measurements[-1], ema=ema, kalman=kf,
                      bayes=np.average(measurements, axis=0, weights=precision),
                      confidence=np.average(measurements, axis=0, weights=weights))
        if fused is not None:
            points["multiview"] = np.mean([*measurements[:-1], fused], axis=0)
    valid = bool(len(tail) == len(obs) and tail[-1].streak >= len(obs) and tail[-1].confirmed)
    return points, dict(hits=len(ids), changes=changes, tail=len(tail), stable_id=int(len(tail)==len(obs)),
                        confirmed=int(valid))


def predictions(items):
    return [(np.r_[x.bbox, x.confidence, x.class_id], x.mask, x.position)
            for x in items if x.class_id >= 0]


def match(b, group):
    peers = [v for v in group if v[0][5] == b[5]]
    if peers:
        overlaps = iou(b[:4], np.array([v[0][:4] for v in peers]))
        if overlaps.max() >= .5:
            return peers[overlaps.argmax()]


def views(items, sides, xyz):
    """Fuse co-registered points only after unambiguous matching in table coordinates."""
    import cv2
    result = []
    for b, mask, pos in predictions(items):
        clouds = [xyz[mask]]
        for others, points in sides:
            peers = [x for x in others if x.class_id == b[5] and np.linalg.norm(x.position-pos) <= .015]
            if len(peers) == 1:
                clouds.append(points[peers[0].mask])
        if len(clouds) > 1:
            cloud = np.concatenate(clouds)
            center = cv2.minAreaRect(cloud[:, :2].astype("f"))[0]
            result.append((b, mask, np.r_[center, np.percentile(cloud[:, 2], 99)/2]))
    return result


def primitive(names, xyz, fg, dest):
    import cv2
    from phase09_instances import bbox, components
    result = []
    for mask in components(fg):
        pts = xyz[mask]
        center, sizes, _ = cv2.minAreaRect(pts[:, :2].astype("f"))
        high = np.percentile(pts[:, 2], 99)
        if min(sizes) >= .017 and max(sizes) <= .035 and abs(high-.028) <= .00548:
            label, point = "block", np.r_[center, high/2]
        elif dest is not None and len(pts) >= 650 and np.linalg.norm(center-dest.center) <= .015:
            label, point = dest.name, np.r_[dest.center, dest.height/2]
        else:
            continue
        result.append((np.r_[bbox(mask), 1., names.index(label)], mask, point))
    return result


@lru_cache(maxsize=1)
def load_optional():
    """Only read existing pinned inputs. Missing mounts are unavailable, bad checksums fail."""
    from phase09_gates_vision import h, init, pinned, candidates
    required = ("grid.pt", "transfer.pt", "yolo11n-seg.pt", pinned.WHEEL)
    absent = [name for name in required if not any(h.INPUT.rglob(name))]
    if absent:
        return None, "missing " + " ".join(absent)
    import fcntl
    with open("/kaggle/temp/phase09_y_detectors.lock", "w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        pinned.PACKAGE = pinned.PACKAGE / str(os.getpid())
        nets, seg = init()
    return (candidates, nets, seg), ""


def detectors(packet, rgb, xyz, fg, items, depths, sides, model, base_ms, side_ms):
    """No scene labels. Top-view boxes are in the same raster for all methods."""
    import torch
    from phase09_gates_probe import policy, detect, bins
    from phase09_instances import classify, describe
    data, refs = packet
    z, cam = data["top"]
    out = {"A": predictions(items)}
    ms = {"A": base_ms}
    tic = perf_counter()
    out["B"] = []
    for box, mask, pos in out["A"]:
        colors = rgb[mask].astype(float)
        colors /= np.maximum(1., colors.sum(1, keepdims=True))
        delta = np.linalg.norm(colors-np.median(colors, axis=0), axis=1)
        pts = xyz[mask][delta <= np.percentile(delta, 80)]
        if len(pts) >= 5:
            pos = np.r_[.5*(pos[:2]+np.median(pts[:, :2], axis=0)), pos[2]]
        out["B"].append((box, mask, pos))
    ms["B"] = base_ms + 1000*(perf_counter()-tic)
    tic = perf_counter()
    median = data | {"top": (np.median(depths, axis=0), cam)}
    out["C"] = predictions(detect(median, refs, model)[0])
    ms["C"] = 1000*(perf_counter()-tic)
    tic = perf_counter()
    out["D"] = views(items, sides, xyz)
    ms["D"] = base_ms + side_ms + 1000*(perf_counter()-tic)
    tic = perf_counter()
    out["E"] = primitive(policy.cat.NAMES, xyz, fg, bins.destination(packet)[0])
    ms["E"] = 1000*(perf_counter()-tic)
    tic = perf_counter()
    out["I"] = [v for v in out["A"] if match(v[0], out["E"]) is not None]
    ms["I"] = base_ms + ms["E"] + 1000*(perf_counter()-tic)
    tic = perf_counter()
    out["J"] = []
    for b, mask, point in out["A"]:
        peers = [m for key in "CDE" if (m := match(b, out[key])) is not None]
        if len(peers) >= 2:
            votes = [(b, mask, point), *peers]
            out["J"].append((b, mask, np.average([v[2] for v in votes], axis=0,
                                                 weights=[v[0][4] for v in votes])))
    ms["J"] = ms["C"] + ms["D"] + ms["E"] + 1000*(perf_counter()-tic)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        optional, missing = load_optional()
        if optional:
            predict, nets, seg = optional
            raw, elapsed = predict(rgb, z, cam, refs["top"], model, nets, seg)
            for key, name in (("F", "B"), ("Ft", "Bt"), ("G", "C")):
                out[key], ms[key] = raw[name], elapsed[name]
            tic = perf_counter()
            out["H"] = []
            for b, mask, point in out["F"]:
                if mask.sum() >= 5:
                    d, = classify(model[0], [describe(mask, None, z, cam, "depth")])
                    if d[4] >= model[2] and d[5] >= 0:
                        out["H"].append((np.r_[b[:5], d[5]], mask, point))
            ms["H"] = ms["F"] + 1000*(perf_counter()-tic)
    return out, ms, missing


def score(predicted, truth, xyz, centers, yaw, names, cutoff):
    import cv2
    from phase09_instances import bbox
    gt, scores = [], {}
    filtered = [v for v in predicted if v[0][4] >= cutoff]
    for name, (mask, _, occ) in truth.items():
        prefix = "cube_" if name == "block" else "bin_"
        box = bbox(mask) if mask.any() else [0]*4
        cls = names.index(name)
        gt.append(dict(name=name, cls=cls, box=box))
        choice = match(np.r_[box, 1., cls], sorted(filtered, key=lambda v: -v[0][4]))
        result = dict(hit=int(choice is not None), occ=occ, mask_iou=0., error_mm="",
                      size_mm="", yaw_deg="", confidence="")
        if choice:
            b, pred, p = choice
            result.update(mask_iou=(mask & pred).sum()/max(1, (mask | pred).sum()), confidence=b[4])
            if np.isfinite(p).all():
                result["error_mm"] = 1000*np.linalg.norm(p-centers[name])
            if name == "block" and pred.sum() >= 5:
                _, wh, deg = cv2.minAreaRect(xyz[pred, :2].astype("f"))
                result.update(size_mm=1000*np.mean(abs(np.array(wh)-.028)),
                              yaw_deg=abs((deg-np.degrees(yaw)+45) % 90-45))
        scores.update({prefix+k: v for k,v in result.items()})
    return dict(gt=json.dumps(gt), pred=json.dumps([b.tolist() for b,_,_ in predicted], allow_nan=False),
                count=len(filtered), cutoff=cutoff, **scores)


def assign(mask, truth):
    """One dominant instance required. Mixed objects don't acquire oracle identities."""
    hit = [name for name, (visible, _, _) in truth.items() if np.any(visible & mask)]
    return hit[0] if len(hit) == 1 else None


def interventions(history, orphan, packet, b, status, truth, centers, voted, model):
    """Scoring channel only. Preserve independent vetoes even on an Oracle substitution."""
    from phase09_gates_probe import gates, policy
    data, refs = packet
    z, cam = data["front"]
    names, parts = policy.cat.NAMES, policy.cat.PARTS
    dest = next(name for name in centers if name != "block")
    for method in "ABCDEFGHIJ":
        tracker = policy.Tracker()
        seen = []
        for frame in history:
            items, ids = [], []
            for raw in frame:
                obj = replace(raw, streak=1)
                key = assign(obj.mask, truth)
                ids.append(key if method != 'G' or raw.status == 'visible' else None)
                if key and method == "B":
                    obj.class_name, obj.class_id, obj.confidence = key, names.index(key), 1.
                if key == "block" and method == "C":
                    obj.position = centers[key].copy()
                    obj.confirmed = False
                    policy.crosscheck([obj], (None, z, None, refs["front"], cam))
                if key and method == "E":
                    obj.dimensions = np.r_[(.028, .028, .028) if key == "block" else
                                           (.210, .210, .048) if key == "round_bin" else (.208, .182, .048)]
                if method in "BEH":
                    obscured = raw.status == "occluded"
                    if method == "H" and key:
                        obscured = truth[key][2] > 0
                    height = parts[obj.class_id].height_mm if obj.class_id >= 0 else 0.
                    if obscured:
                        obj.status = "occluded"
                    elif model[1].get(obj.class_name, np.inf) > 10 or obj.confidence < .75:
                        obj.status = "uncertain"
                    elif abs(obj.dimensions[2]*1000-height) > .16*height+1:
                        obj.status = "height_mismatch"
                    else:
                        obj.status = "visible"
                items.append(obj)
            tracker.update(items)
            seen.append(ids)
        target = cube(items)
        end = b.center if b else None
        left = orphan
        if method == "D" and b:
            end = centers[dest][:2]
        if method == "F":
            # Valid solely in this diagnostic with a known cube, bin and no other table objects.
            explained = np.zeros_like(left)
            for key in ids:
                if key:
                    explained |= truth[key][0]
            left = left & ~explained
        if method == "G":
            for obj, key in zip(items, ids, strict=True):
                if key and all(frame.count(key) == 1 for frame in seen):
                    obj.streak = len(history)
        failures = gates(items, left.sum(), b)
        if status != "clear":
            failures.append("bin_"+status)
        pos = target.position if target else None
        height = target.dimensions[2] if target else None
        if method == "I":
            # Complete knowledge of this two-object HOME fixture. Never passed to the FSM.
            pos, end, height, failures = centers["block"], centers[dest][:2], .028, []
        if method == "J":
            if len(voted) != 2 or not all(match(np.r_[x.bbox, x.confidence, x.class_id], voted)
                                          for x in items):
                failures.append("consensus")
            if target:
                chosen = match(np.r_[target.bbox, target.confidence, target.class_id], voted)
                if chosen:
                    pos = chosen[2]
        yield method, pos, height, end, sorted(set(failures))


def oracle_rows(common, planner, history, orphan, packet, b, status, truth, centers, voted, model):
    from types import SimpleNamespace
    from phase09_feedback import scenes, h as ref
    from phase09_pitch_sensing import ik
    mj, m, _, _, (qa, ua, *_) = planner.empty
    scenes.reset(mj, m, planner.d, qa, ua, ref.sample(0, "empty"))
    check = ik(planner, SimpleNamespace(event=lambda *a, **k: None))
    dest = next(name for name in centers if name != "block")
    rows = []
    for method, pos, high, end, failures in interventions(
            history, orphan, packet, b, status, truth, centers, voted, model):
        stage = "not_checked"
        if not failures:
            obj = SimpleNamespace(position=tuple(pos[:2]), height=high)
            stage = check(obj, tuple(end), 0., None) or "all_endpoints"
        rows.append(dict(**common, method=method, oracle=int(method not in "AJ"),
                         cube_found=int(pos is not None), bin_found=int(end is not None),
                         target_mm=1000*np.linalg.norm(pos-centers["block"]) if pos is not None else "",
                         bin_mm=1000*np.linalg.norm(end-centers[dest][:2]) if end is not None else "",
                         reject="|".join(failures), eligible=int(not failures), stage=stage,
                         ik_endpoints=int(stage == "all_endpoints")))
    return rows


def probe(args, item, capture=None):
    from phase09_gates_probe import layout, cam, bins, policy, detect, frame_truth, unknown
    from phase09_sight import shift
    t, r, p, model = args
    scene, seed = layout(item), int(item["seed"])
    t.configure(seed, False)
    t.place(scene.props(cam.scene.prop))
    common = dict(seed=seed, group=item["group"], scene=item["scene"], dispatch=0)
    history, depths, track_rows = [], [], []
    tracker = policy.Tracker()
    elapsed = 0.
    for i in range(max(WINDOWS)):
        data, refs = t.snapshot(r, seed, i)
        tic = perf_counter()
        items, n = detect(data, refs, model)
        history.append(tracker.update(items))
        base_ms = 1000*(perf_counter()-tic)
        elapsed += base_ms
        if i < 3:
            depths.append(data["top"][0])
        if i == 0 or (i == 1 and status != "clear"):
            b, status = bins.destination((data, refs))
        if i+1 not in WINDOWS:
            continue
        xyz, _, fg = bins.cloud((data, refs))
        sides = []
        side_ms = 0.
        for j, offset in enumerate((-.085, .085)):
            with shift(t, offset):
                side = t.snapshot(r, seed, 100+2*i+j)
                tic = perf_counter()
                sides.append((detect(*side, model)[0], bins.cloud(side)[0]))
                side_ms += 1000*(perf_counter()-tic)
        if i == 2:
            first = data, refs
            first_cloud = xyz
            orphan = unknown(data, refs, items)
            assert orphan.sum() == n
            r.update_scene(t.d, camera="top", scene_option=t.opts)
            rgb = r.render().copy()
            out, ms, missing = detectors(first, rgb, xyz, fg, items, depths, sides, model,
                                         base_ms, side_ms)
        fused = [pt for box, _, pt in views(items, sides, xyz) if box[5] == policy.cat.NAMES.index("block")]
        outputs, diag = track(history, fused[0] if len(fused) == 1 else None)
        for method, point in outputs.items():
            track_rows.append(dict(**common, **diag, frames=i+1, method=method, point=point,
                                   detection_ms=elapsed + (side_ms if method == "multiview" else 0.)))

    # GT is accessed after all sensor computations. No feedback into policy or tracking.
    ids, truth = frame_truth(t, r, scene)
    centers = {"block": t.d.body("block").xpos.copy(), scene.shape: np.r_[scene.dest[:2], .024]}
    for row in track_rows:
        point = row.pop("point")
        row["error_mm"] = 1000*np.linalg.norm(point-centers["block"]) if point is not None else ""
    detect_rows = []
    for method in ("A", "B", "C", "D", "E", "F", "Ft", "G", "H", "I", "J"):
        threshold = {"F": .2, "Ft": .2, "G": .10, "H": .20, "E": 1.}.get(method, model[2])
        metrics = score(out.get(method, []), truth, first_cloud, centers, scene.cube[2],
                        policy.cat.NAMES, threshold)
        detect_rows.append(dict(**common, method=method, available=int(method in out),
                                missing="" if method in out else missing, ms=ms.get(method, ""),
                                **(metrics if method in out else dict.fromkeys(metrics, ""))))
    oracle = oracle_rows(common, p, history[:3], orphan, first, b, status, truth, centers, out["J"], model)
    assert t.d.time == 0
    if capture is not None:
        from phase09_gates_probe import h
        teacher = {"ids": ids}
        for k,(mask, visible, _) in truth.items():
            teacher[k] = mask
            teacher[k+"_without_arm"] = visible
            teacher[k+"_center"] = centers[k]
        detect_rows[0].update(capture.finish(h.OUT,seed,rgb,orphan,history,out,teacher))
    return detect_rows, track_rows, oracle
