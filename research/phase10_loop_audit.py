"""Kaggle post-hoc analysis of sealed holdout recordings. No controller or plant action."""
from base64 import b64encode
from copy import copy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import zlib
import cv2
import numpy as np
import torch
import phase09_pitch_review as review
from phase09_pitch_roll import DATA, JOB, ledger
from phase09_gates_probe import h, rig, layout, parallel, cam, bin_metrics, bins
from phase09_instances import Camera
from phase10_loop_sensor import propose
from unittest.mock import patch


def encode(mask):
    return b64encode(zlib.compress(np.packbits(mask).tobytes(), 9)).decode()


def evidence(depth, mask, truth, meta):
    """Rescore the identical depth packet with and without the recorded proposal mask."""
    z, cal = depth["top"], depth["top_cal"]
    camera = Camera(cal[:3], cal[3:12].reshape(3,3), float(cal[-1]), z.shape)
    packet = ({"top":(z, camera)}, {"top":depth["top_ref"]})
    xyz, _, fg = bins.cloud(packet)
    rim = (xyz[...,2]>.043) & (xyz[...,2]<.055) & fg
    target = rim & truth
    roi = propose(fg,mask)
    _, status, whole = bin_metrics(packet)
    assert status == meta["veto_probe"]
    part = {}
    if int(meta["detections"]) == 1 and mask.any():
        with patch.object(bins.cam.policy.ins, "components", lambda x:[propose(x,mask)]):
            _, outcome, part = bin_metrics(packet)
        assert outcome == meta["proposal"]
    return dict(depth=status, proposal=meta["proposal"], returned=meta["reason"],
                rim_visible=int(target.sum()), rim_kept=int((roi & target).sum()),
                full_sectors=round(32*whole["rim"]) if whole else None,
                mask_sectors=round(32*part["rim"]) if part else None,
                obstacle=part.get("occluder"), floor_fraction=part.get("floor_frac"))


def annotate(data, track, observations, weight):
    # Split the destination observation records from 9y's unchanged instance matcher.
    records = data["sensor.jsonl"].splitlines()
    predictions = []
    instances = []
    for record in records:
        row = json.loads(record)
        if row["kind"] == "observation" and "weight" in row["data"]:
            predictions.append(row["data"])
        else:
            instances.append(record)
    reduced = dict(data, **{"sensor.jsonl":b"\n".join(instances)})
    matched = review.annotate(reduced, track)
    by_id = {int(x["packet"]):x for x in observations if x["net_ms"]}
    overlays = []
    for pred in predictions:
        k = pred["packet"]
        item = by_id.pop(k)
        rgb = data[f"sensor/native{k}.npz"]["top"]
        ref = cv2.resize(rgb, (128,96), interpolation=cv2.INTER_AREA)
        assert sha256(ref).hexdigest() == item["rgb_sha"] == pred["rgb_sha"]
        assert pred["weight"] == weight
        mask = data[pred["path"]]["mask"]
        assert mask.shape == (96,128) and int(mask.sum()) == int(item["pred_px"])
        truth = data[f"truth/seg{k}.npz"]
        target, = [x for x in ("round_bin","square_bin") if x in truth]
        actual = cv2.resize(truth[target].astype(np.uint8), (128,96), interpolation=cv2.INTER_NEAREST).astype(bool)
        iou = float((actual & mask).sum()/max(1,(actual | mask).sum()))
        assert abs(iou-float(item["iou"])) < 1.e-10
        diagnosis = evidence(data[f"sensor/depth{k}.npz"], mask, truth[target], item)
        overlays.append(dict(track=track, packet=k, area=int(mask.sum()), mask=encode(mask), **diagnosis))
    assert not by_id
    return matched, overlays


def archive(root, bill, trial):
    folder = root/bill["path"]
    index = folder/"index.json"
    assert ledger.filehash(index) == bill["index"]
    assert json.loads(index.read_bytes())["sha256"] == bill["payload"]
    assert index.stat().st_size+(folder/"payload.zst").stat().st_size == int(bill["size"])
    data = dict(review.unpack(folder))
    assert sha256(data["manifest.json"]).hexdigest() == bill["manifest"]
    meta = json.loads(data["manifest.json"])
    assert meta["complete"] and meta["id"] == folder.name and meta["scene"] == trial["scene"]
    assert meta["split"] == trial["split"] == ("validation" if JOB == "loop-proof" else "test")
    assert meta["physics"] == len(data["sensor/physics.npz"]["ctrl"]) == int(bill["samples"])
    assert meta["frames"] == len(data["sensor/control.npz"]["q"]) == int(bill["states"])
    return data


def diagnostics(t, data, row, closest):
    """A raw zero is not evidence of contact. Bound this pair at this sample only."""
    from phase09_pitch_yclear import body_support, interval
    plans = (json.loads(line) for line in data.get("plans.jsonl", b"").splitlines())
    ik = [x["data"] for x in plans if x["kind"] == "ik"]
    assert len(ik) == int(row["calls"])
    approved = sum(bool(x["admitted"]) for x in ik)
    physics = data["sensor/physics.npz"]
    out = dict(ik_queries=len(ik), ik_admitted=approved,
               load_peak=float(np.max(physics["load"])) if len(physics["ctrl"]) else None)
    # The 30 Hz minimum is the raw MuJoCo measurement. Do not claim the
    # diagnostic interval bounds the entire trajectory or any other pair.
    if closest["bin_mm"] <= 0:
        d = copy(t.d)
        i = int(np.argmin(abs(data["sensor/control.npz"]["time"] - closest["at_s"])))
        d.qpos[:] = data["truth/replay.npz"]["qpos"][i]
        t.mj.mj_fwdPosition(t.m, d)
        a, b = closest["geom"], closest["other"]
        lo, hi, steps = interval(body_support(t,d,a), body_support(t,d,b),
                                 d.geom_xpos[a]-d.geom_xpos[b])
        out.update(pair_lower_mm=1000*lo, pair_upper_mm=1000*hi, bound_steps=steps,
                   pair_contacts=sum({c.geom1,c.geom2} == {a,b} for c in d.contact))
    return out


def worker(i):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs = {json.loads(f.with_name("runtime.json").read_text())["job"]:f.parent
              for f in h.INPUT.rglob("receipts.csv") if (f.parent/"blocks").is_dir()}
    assert inputs.keys() == DATA["jobs"].keys()
    frozen = ledger.filehash(Path("allocation.json"))
    proofs = json.loads(Path("proof.json").read_text())
    audit, objects, masks = [], [], []
    with rig() as (t, r, _, _):
        if not i:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(job=JOB, allocation=frozen, commands=0,
                proof=ledger.filehash(Path("proof.json")), mujoco=t.mj.__version__, host=review.host())))
        for job, part in DATA["jobs"].items():
            root = inputs[job]
            assert json.loads((root/"runtime.json").read_text())["allocation"] == frozen
            if not i:
                for name, expected in proofs[job].items():
                    assert ledger.filehash(root/name) == expected, (job, name)
            trials = review.read(root/"trials.csv")
            observed = review.read(root/"observations.csv")
            receipts = {x["track"]:x for x in review.read(root/"receipts.csv")}
            with ZipFile(root/"replay.zip") as replay:
                for sample in part[i::3]:
                    seed = sample["seed"]
                    scene = layout(sample)
                    t.configure(seed,False)
                    t.place(scene.props(cam.scene.prop))
                    for row in (x for x in trials if int(x["seed"]) == seed):
                        track = row["track"]
                        bill = receipts[track]
                        data = archive(root, bill, row)
                        result = review.playback(data, replay, track)
                        clearance = review.clearance(t,data,scene.shape)
                        if JOB == "loop-audit":
                            result.update(diagnostics(t, data, row, clearance))
                        matched, overlays = annotate(data,track,[s for s in observed if s["track"]==track],DATA["weight"])
                        objects.extend(matched)
                        masks.extend(overlays)
                        phys = data["sensor/physics.npz"]
                        assert len(phys["ctrl"]) == int(row["steps"])
                        audit.append(dict(track=track, verified=1, bytes=bill["size"], packets=bill["packets"],
                             yolo_calls=len(overlays), **clearance, **result))
                    print("AUDIT", seed, flush=True)
    return audit, objects, masks


if __name__ == "__main__":
    parallel(worker, ("audit", "instances", "masks"))
