"""Phase 9c. Compare saved BC histories over the same pre-limit time intervals."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FPS = 30
N = 10 * FPS
SEEDS = (11, 23, 37, 53, 71)
AXES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CONDITIONS = {"A": {}, "C": {"kv": 4}, "G": {"delay": 3, "arm_only": True},
              "F": {"kv": 4, "delay": 3, "arm_only": True}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(mask):
    """An unobserved crossing is right-censored at len(mask)."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else len(mask)


def endpoints(q, lo, hi, clipped):
    # Each entry is the EXCLUSIVE stop index for q. A command at t changes q[t+1].
    near = np.deg2rad(1)
    shoulder = first(q[:, 1] <= lo[1] + near)
    arm = first((np.minimum(q-lo, hi-q) <= near).any(axis=1))
    return shoulder, min(arm, first(clipped) + 1)


def motion(q):
    if len(q) < 3:
        raise ValueError("Need at least three common poses for acceleration")
    step = np.diff(q, axis=0)
    accel = np.diff(step, axis=0) * FPS**2
    return float(np.sqrt(np.mean(np.rad2deg(step)**2))), float(np.sqrt(np.mean(accel**2)))


def load_trial(root, meta, row):
    path, = root.rglob(row["file"])
    assert digest(path) == row["sha256"]
    x = np.genfromtxt(path, names=True, delimiter=",")
    assert len(x) == meta["steps"]
    np.testing.assert_allclose(x["t_s"], np.arange(len(x))/FPS, atol=1e-8, rtol=0)
    np.testing.assert_allclose(x["next_s"], (1+np.arange(len(x)))/FPS, atol=1e-8, rtol=0)

    def arm(name):
        return np.column_stack([x[f"{name}_{i}"] for i in range(5)])

    current, following = arm("q"), arm("q_next")
    np.testing.assert_array_equal(following[:-1], current[1:])
    q = np.vstack([current[0], following])
    raw, goal, applied = arm("before"), arm("goal"), arm("ctrl")
    assert np.isfinite([current, following, raw, goal, applied]).all()
    lo, hi = (np.array(meta[key][:5]) for key in ("lower_rad", "upper_rad"))
    np.testing.assert_allclose(goal, np.clip(raw, lo, hi), rtol=0, atol=1e-8)
    d = meta["settings"].get("delay", 0)
    queued = np.vstack([np.tile(q[0], (d, 1)), goal])[:len(x)]
    np.testing.assert_allclose(applied, queued, rtol=0, atol=1e-8)
    if "q_arm_rad" in row:
        np.testing.assert_allclose(q, row["q_arm_rad"], rtol=0, atol=1e-8)
    return q, raw, goal, applied


def oppose(q, raw, goal, applied):
    # Current raw or clipped target vs delayed target, and separately vs actual motion.
    now = q[3:-1]
    vectors = {"raw": raw[3:]-now, "limited": goal[3:]-now, "applied": applied[3:]-now,
               "movement": q[4:]-now}
    result = {}
    for a, b in (("raw", "applied"), ("limited", "applied"), ("raw", "movement")):
        x, y = vectors[a], vectors[b]
        valid = (np.linalg.norm(x, axis=1)>1e-10) & (np.linalg.norm(y, axis=1)>1e-10)
        result[f"{a}_{b}_valid"] = int(valid.sum())
        result[f"{a}_{b}_opposite"] = int((valid & ((x*y).sum(axis=1)<0)).sum())
    return result


def compare(q0, q1, stop):
    rows = {"last_frame": stop-1, "seconds": (stop-1)/FPS}
    before, after = motion(q0[:stop]), motion(q1[:stop])
    for label, a, b in zip(("deg_step", "accel_rad_s2"), before, after):
        rows.update({label+"_original": a, label+"_masked": b, label+"_drop_pct": 100*(1-b/a)})
    return rows


def aggregate(rows):
    out = {"pairs": len(rows), "last_frame_range": [f(r["last_frame"] for r in rows) for f in (min,max)]}
    for label, offset in (("deg_step", 0), ("accel_rad_s2", 1)):
        n = [r["last_frame"]-offset for r in rows]
        a, b = [float(np.sqrt(np.average([r[label+"_"+mode]**2 for r in rows], weights=n)))
                for mode in ("original", "masked")]
        pct = [r[label+"_drop_pct"] for r in rows]
        out[label] = dict(samples=sum(n), original=a, masked=b, drop_pct=100*(1-b/a),
                          seed_median_pct=float(np.median(pct)), seed_range_pct=[min(pct), max(pct)],
                          lower_pairs=sum(p>0 for p in pct))
    return out


def plot(pairs, common, path):
    fig, layout = plt.subplots(2, 2, figsize=(10.6, 6.3), layout="constrained")
    colors = ("#335b88", "#bc541e")
    for col, label in enumerate("AC"):
        group = [pairs[label, s] for s in SEEDS]
        for i, name in enumerate(("Original BC", "Arm history masked")):
            q = np.stack([p[i] for p in group])
            for row in range(2):
                ax = layout[row, col]
                if row == 0:
                    t = np.arange(N+1)/FPS
                    y = np.rad2deg(q[:,:,1])
                else:
                    t = np.arange(1, common-1)/FPS
                    y = np.sqrt(np.mean((np.diff(q[:,:common], n=2, axis=1)*FPS**2)**2, axis=2))
                ax.fill_between(t, y.min(0), y.max(0), color=colors[i], alpha=.14)
                ax.plot(t, np.median(y, axis=0), color=colors[i], lw=2, marker="o" if row else None,
                        label=name)
                ax.grid(axis="y", alpha=.18)
        top, low = layout[:,col]
        top.set(title=("A   /   Stock damping" if col==0 else "C   /   4 × damping"),
                xlabel="Time (s)", xlim=(0,10), ylim=(-106,106))
        top.axhline(-99, color="#6b354a", ls="--", lw=1)
        top.axvspan(0,(common-1)/FPS, color="#62b396", alpha=.3)
        low.set(xlabel="Acceleration sample time (s)", ylim=(0,None), xticks=t)
        low.set_xticklabels([f"{v:.3f}" for v in t])
    layout[0,0].set_ylabel("Shoulder lift (°)")
    layout[1,0].set_ylabel("Arm acceleration RMS (rad/s²)")
    layout[0,0].legend(loc="upper right", fontsize=8)
    upper = max(ax.get_ylim()[1] for ax in layout[1])
    for ax in layout[1]:
        ax.set_ylim(0,upper)
    fig.suptitle(f"BC  /  5 layouts, median and range  /  bottom panels use only frames 0–{common-1}")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main(root, out):
    start = perf_counter()
    pairs, sources, bounds, details = {}, {}, {}, []
    bc = None
    for label, config in CONDITIONS.items():
        for mask in (False, True):
            name = ("mask_" if mask else "")+label
            path, = root.rglob(name+".json")
            meta = json.loads(path.read_text())
            sources[path.name] = digest(path)
            assert meta["label"] == name and meta["axes"][:5] == AXES
            assert meta["settings"] == ({**config,"mask_arm_history":True} if mask else config)
            assert (meta["fps"], meta["substeps"], meta["steps"]) == (FPS,20,N if mask else 1440)
            assert [e["seed"] for e in meta["episodes"]] == list(SEEDS)
            reference = [meta[k] for k in ("baseline","response","weights","lower_rad","upper_rad")]
            if bc is None:
                bc = reference
            assert bc == reference and meta["weights"]["bc"]["epoch"] == 8
            lo, hi = (np.array(meta[key][:5]) for key in ("lower_rad", "upper_rad"))
            for run in meta["episodes"]:
                seed = run["seed"]
                key = label, seed
                q, raw, goal, applied = load_trial(root, meta, run)
                if not mask and label in "GF":
                    details.append(dict(condition=label, seed=seed, **oppose(q,raw,goal,applied)))
                q = q[:N+1]
                clipped = (raw[:N] != goal[:N]).any(axis=1)
                shoulder, strict = endpoints(q, lo, hi, clipped)
                if mask:
                    np.testing.assert_allclose(pairs[key][0][:2], q[:2], atol=1e-6, rtol=0)
                pairs.setdefault(key, []).append(q)
                bounds.setdefault(key, []).append((shoulder, strict))
    common = min(b[0] for key in bounds if key[0] in "AC" for b in bounds[key])
    strict_common = min(b[1] for key in bounds if key[0] in "AC" for b in bounds[key])
    rows = []
    for (label, seed), (q0,q1) in pairs.items():
        b0, b1 = bounds[label,seed]
        windows = {"paired":min(b0[0],b1[0]), "preclip":min(b0[1],b1[1]), "full10":N+1}
        if label in "AC":
            windows.update(common=common, common_preclip=strict_common)
        for name, stop in windows.items():
            rows.append(dict(condition=label, seed=seed, window=name,
                             first_original=b0[0] if b0[0]<=N else None,
                             first_masked=b1[0] if b1[0]<=N else None,
                             near_original=int((q0[1:,1]<=lo[1]+np.deg2rad(1)).sum()),
                             near_masked=int((q1[1:,1]<=lo[1]+np.deg2rad(1)).sum()),
                             **compare(q0, q1, stop)))
    summary = {}
    for k in CONDITIONS:
        group = [r for r in rows if r["condition"]==k]
        summary[k] = {w:aggregate([r for r in group if r["window"]==w])
                      for w in sorted({r["window"] for r in group})}
    for filename, data in (("paired.csv",rows), ("direction.csv",details)):
        with (out/filename).open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    plot(pairs,common,out/"prelimit.png")
    report = dict(source=digest(Path(__file__)), inputs=sources, fps=FPS, n=N, seeds=SEEDS, axes=AXES,
                  margin_deg=1, shoulder_lower_rad=float(lo[1]), weights=bc[2], numpy=np.__version__,
                  matplotlib=matplotlib.__version__, summary=summary, seconds=perf_counter()-start)
    (out/"prelimit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Verified",len(pairs),"pairs. Shared A/C final frames",common-1,strict_common-1)


if __name__=="__main__":
    main(Path("/kaggle/input"), Path("/kaggle/working"))
