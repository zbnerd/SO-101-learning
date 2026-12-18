"""Validate Kaggle versions and publish measurements, aggregate tables and compact replays."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np

from phase09_fleet_protocol import jobs, OBJECTS, HISTORICAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase09-fleet-v1"
FIG = ROOT / "figures/phase09/fleet"
SLUG = "geekdele/so101-phase09-fleet"
STAGES = (
    "selected",
    "plan",
    "approach",
    "down",
    "admitted",
    "bilateral",
    "lift",
    "hold",
    "transfer",
    "lower",
    "opened",
    "withdraw",
    "seated",
    "verified",
    "physical",
    "home",
    "complete",
    "strict_complete",
)
DENOM = dict(
    plan="selected",
    approach="plan",
    down="approach",
    admitted="down",
    bilateral="down",
    lift="admitted",
    hold="lift",
    transfer="end_hold",
    lower="transfer",
    opened="lower",
    withdraw="opened",
    seated="withdraw",
    verified="withdraw",
    physical="seated",
    home="verified",
    complete="home",
    strict_complete="complete",
)
SPLITS = {1: "dev", 2: "shape", 3: "test"}
BLOBS = ("trials.csv", "proposals.csv", "tracks.csv", "fleet.json")


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def wilson(k, n):
    if not 0 <= k <= n:
        raise ValueError((k, n))
    if not n:
        return None, None, None
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    delta = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return p, max(0.0, c - delta), min(1.0, c + delta)


def ok(r, k):
    return int(r.get(k) or 0)


def fingerprint(file):
    return sha256(file.read_bytes()).hexdigest()


def sources(base, v):
    src = base / f"src{v}"
    card = json.loads((src / "kernel-metadata.json").read_text())
    assert (
        card["id"] == SLUG
        and card["is_private"]
        and not (card["enable_gpu"] or card["enable_tpu"] or card["enable_internet"])
    )

    def source(path):
        return [
            "".join(c["source"]).strip() for c in json.loads(path.read_text())["cells"]
        ]

    cells = source(src / card["code_file"])
    draft = base / SPLITS.get(v, "clearance") / card["code_file"]
    if draft.exists():
        assert cells == source(draft)
    index = {}
    for block in cells:
        if block.startswith("%%writefile"):
            path, _, code = block.partition("\n")
            index[Path(path).name] = sha256((code + "\n").encode()).hexdigest()
    return card, index, sha256("\0".join(cells).encode()).hexdigest()


def stage_counts(rows):
    summary = []
    for key in STAGES:
        if not any(key in r for r in rows):
            continue
        n = len(rows)
        k = sum(ok(r, key) for r in rows)
        prev = DENOM.get(key)
        opportunities = sum(ok(r, prev) for r in rows) if prev else n
        p, lo, hi = wilson(k, n)
        conditional, cl, ch = wilson(k, opportunities)
        summary.append(
            dict(
                stage=key,
                n=n,
                k=k,
                p=p,
                lo95=lo,
                hi95=hi,
                given=prev or "all",
                opportunities=opportunities,
                conditional=conditional,
                lo_given=cl,
                hi_given=ch,
            )
        )
    return summary


def load_run(base, v):
    folder = base / f"out{v}"
    split = SPLITS[v]
    card, index, nb = sources(base, v)
    trial = read(folder / "trials.csv")
    tracks = read(folder / "tracks.csv")
    props = read(folder / "proposals.csv")
    meta = json.loads((folder / "fleet.json").read_text())
    assert meta["split"] == split and meta["count"] == len(trial) == len(
        set(x["scene"] for x in trial)
    )
    assert {(r["mode"], r["name"], int(r["seed"])) for r in trial} == set(jobs(split))
    seeds = {r["seed"] for r in trial}
    assert all(row["seed"] in seeds for row in tracks + props)
    for file, digest in meta["sources"].items():
        assert index[file] == digest, file
        if v == 3:
            assert fingerprint(ROOT / "research" / file) == digest
    for file in BLOBS:
        shutil.copyfile(folder / file, OUT / f"{split}_{file}")
    meta.update(
        version=v,
        slug=SLUG,
        base=card["kernel_sources"],
        docker=card.get("docker_image"),
        private=card["is_private"],
        gpu=card["enable_gpu"],
        internet=card["enable_internet"],
        url=f"https://www.kaggle.com/code/{SLUG}/versions/{v}",
        output="/kaggle/working/",
        files={k: fingerprint(folder / k) for k in BLOBS},
        cells=nb,
        model=index.get("phase09_scene_view.py"),
        pick=index.get("pick.json"),
        wall_worker_s=sum(float(r["elapsed"]) for r in trial),
        physical_s=sum(float(r["duration"]) for r in trial),
    )
    by_label = defaultdict(list)
    for row in trial:
        by_label[row["mode"], row["name"]].append(row)
        assert int(row["steps"]) <= 18000
        if ok(row, "complete"):
            assert all(
                ok(row, key)
                for key in ("verified", "seated", "physical", "lift", "hold", "home")
            )
            assert not any(
                ok(row, key)
                for key in ("wrong", "collision", "unexpected", "drop", "lost")
            )
        if row["mode"] in ("multiple", "duplicate", "absent", "by_id", "legacy"):
            assert int(row["steps"]) == 0
        if v == 3 and row["name"] == "glasses":
            assert not ok(row, "down")
    summary = []
    for (mode, name), group in sorted(by_label.items()):
        summary.extend(
            dict(split=split, mode=mode, name=name, **x) for x in stage_counts(group)
        )
    return trial, tracks, props, meta, summary


def pairing(dev, shape):
    prior = {r["seed"]: r for r in dev}
    rows = []
    for r in shape:
        p = prior[r["seed"]]
        assert r["scene"] == p["scene"]
        rows.append(
            dict(
                seed=r["seed"],
                name=r["name"],
                old_width_mm=p["width_mm"],
                new_width_mm=r["width_mm"],
                old_both=p["bilateral"],
                new_both=r["bilateral"],
                old_hold=p["hold"],
                new_hold=r["hold"],
                old_end=p["reason"],
                new_end=r["reason"],
                change=ok(r, "hold") - ok(p, "hold"),
            )
        )
    return rows


def clips(base, v, rows):
    """Validate every retrieved replay. Preserve one-at-a-time terminal rejections too."""
    folder = base / f"out{v}"
    lookup = {int(r["seed"]): r for r in rows}
    if v == 1:
        blobs = {
            f.name: f.read_bytes()
            for f in (folder / "fleet_3200301.npz", folder / "fleet_3200308.npz")
        }
    else:
        with ZipFile(folder / "fleet.zip") as z:
            blobs = {k: z.read(k) for k in z.namelist()}
    for name, data in sorted(blobs.items()):
        seed = int(Path(name).stem.split("_")[-1])
        row = lookup[seed]
        with np.load(BytesIO(data), allow_pickle=False) as record:
            r = dict(record)
        assert sha256(r["xyz"][0].astype("<f8").tobytes()).hexdigest() == row["scene"]
        assert r["reason"] == row["reason"] and str(r["request"]) == row["name"]
        assert abs(r["time"][-1] - float(row["duration"])) < 1e-8
        assert r["time"][0] == 0 and (np.diff(r["time"]) > 0).all()
        assert r["q"].shape == (len(r["time"]), 6)
        assert len(r["state"]) == len(r["time"]) == len(r["force"]) + 1
        assert np.isfinite(r["q"]).all() and np.isfinite(r["xyz"]).all()
        yield seed, r, row


def pack(base, runs):
    keys = set()
    listing = []
    with ZipFile(FIG / "replay.zip", "w") as output:
        for v, rows in enumerate(runs, 1):
            props = read(base / f"out{v}" / "proposals.csv")
            positions = {
                (r["seed"], r["key"]): [float(r[k]) for k in "xyz"] for r in props
            }
            for seed, r, row in clips(base, v, rows):
                mode = row["mode"]
                name = row["name"]
                if mode == "legacy" or v == 1:
                    key = (v, seed)
                elif mode in ("mixed", "twin", "solo") and name in OBJECTS[:3]:
                    key = (v, mode, name, ok(row, "strict_complete"), row["reason"])
                elif mode == "solo":
                    key = (v, mode, name)
                else:
                    key = (v, mode, name, ok(row, "complete"), ok(row, "plan"))
                if key in keys:
                    continue
                keys.add(key)
                r.update(
                    success=ok(row, "complete"),
                    strict=ok(row, "strict_complete"),
                    version=v,
                    mode=mode,
                    others_preserved=ok(row, "first_ok"),
                    destination=[
                        float(row.get(k) or "nan")
                        for k in ("goal_x", "goal_y", "goal_z")
                    ],
                    pre=positions.get((str(seed), row.get("choice")), [np.nan] * 3),
                )
                buf = BytesIO()
                np.savez_compressed(buf, **r)
                output.writestr(ZipInfo(f"fleet_{seed}.npz"), buf.getvalue())
                listing.append(
                    dict(
                        seed=seed,
                        version=v,
                        mode=mode,
                        name=name,
                        frames=len(r["q"]),
                        complete=r["success"],
                        strict=r["strict"],
                        reason=row["reason"],
                        scene=row["scene"],
                    )
                )
    write(OUT / "replay.csv", listing)
    return listing


def instance_matches(base, test):
    """One-to-one, 10 mm xy association against initial held-out scene labels, audit only."""
    from scipy.optimize import linear_sum_assignment

    trials, tracks, _, _, _ = test
    seen = defaultdict(list)
    for r in tracks:
        if r["frame"] == "2" and r["label"] not in ("round_bin", "square_bin"):
            seen[int(r["seed"])].append(r)
    scenes = {}
    for seed, x, row in clips(base, 3, trials):
        if row["mode"] in ("multiple", "legacy", "by_id", "mixed", "twin"):
            scenes[seed] = [
                (n.removeprefix("second_"), *p[:3])
                for n, p in zip(x["names"], x["xyz"][0])
                if not n.endswith("_bin")
            ]
    result = []
    for trial in trials:
        seed = int(trial["seed"])
        if trial["mode"] == "solo":
            targets = [
                (trial["name"], float(trial["true_x"]), float(trial["true_y"]), None)
            ]
        elif seed in scenes:
            targets = scenes[seed]
        else:
            continue
        obs = seen[seed]
        pred = np.array([[float(x["x"]), float(x["y"])] for x in obs]).reshape(-1, 2)
        gt = np.array([r[1:3] for r in targets])
        dist = np.linalg.norm(gt[:, None] - pred[None], axis=2) * 1000
        matched = {
            i: j for i, j in zip(*linear_sum_assignment(dist)) if dist[i, j] <= 10
        }
        for i, target in enumerate(targets):
            j = matched.get(i)
            x = obs[j] if j is not None else None
            result.append(
                dict(
                    seed=seed,
                    mode=trial["mode"],
                    truth=target[0],
                    label=x["label"] if x else "-",
                    position_mm=dist[i, j] if x else "",
                    track=x["track"] if x else "",
                    streak=x["seen"] if x else "",
                    state=x["visible"] if x else "missing",
                    cross=x["front"] if x else "",
                )
            )
        for j, x in enumerate(obs):
            if j not in matched.values():
                result.append(
                    dict(
                        seed=seed,
                        mode=trial["mode"],
                        truth="-",
                        label=x["label"],
                        position_mm="",
                        track=x["track"],
                        streak=x["seen"],
                        state=x["visible"],
                        cross=x["front"],
                    )
                )
    return result


def orientation(base, test):
    """Truth only here. Rotationally symmetric cylinder yaw is not an observable label."""
    rows = []
    for seed, x, row in clips(base, 3, test):
        name = row["name"]
        if name not in ("block", "brick", "glasses") or not row.get("pca"):
            continue
        # Only trials with retained single-object trajectories or retained four-object previews.
        if row["mode"] not in ("solo", "multiple", "legacy") or not (
            ok(row, "plan") or row["mode"] != "solo"
        ):
            continue
        i = list(x["names"]).index(name)
        pos = x["xyz"][0, i]
        qw, qx, qy, qz = pos[3:]
        assert abs(qx) + abs(qy) < 1e-6
        yaw = np.arctan2(2 * qw * qz, 1 - 2 * qz * qz)
        axis = yaw + (0 if name == "block" else np.pi / 2)
        period = np.pi / 2 if name == "block" else np.pi

        def error(v, actual):
            return np.degrees(
                abs((float(v) - actual + 0.5 * period) % period - 0.5 * period)
            )

        center = np.array([float(row[k]) for k in ("center_x", "center_y")])
        rows.append(
            dict(
                seed=seed,
                mode=row["mode"],
                name=name,
                yaw_rad=yaw,
                pca_deg=error(row["pca"], axis),
                mar_deg=error(row["mar"], axis),
                selected_deg=error(row["axis"], yaw) if row.get("axis") else "",
                box_mm=1000 * np.linalg.norm(center - pos[:2]),
                region_mm=row["xy_mm"],
            )
        )
    return rows


def statistics(trials):
    rows = []
    for name in OBJECTS[:3]:
        group = [r for r in trials if r["mode"] == "solo" and r["name"] == name]
        for k in (
            "xy_mm",
            "width_mm",
            "height_mm",
            "axis_error_deg",
            "peak_pad_n",
            "peak_floor_n",
            "push_mm",
            "turn_deg",
            "slip_max",
            "max_n",
            "min_n",
            "mean_limit_n",
            "mean_load_n",
            "placement_mm",
            "turn_max",
            "carry_turn_deg",
            "pred_body",
            "late_gap",
            "step_bound",
            "rest_error",
            "duration",
            "elapsed",
            "release_mm",
            "rotation_deg",
            "placement_mm_success",
        ):
            x = []
            for r in group:
                key = "placement_mm" if k == "placement_mm_success" else k
                if r.get(key) and (k != "placement_mm_success" or ok(r, "complete")):
                    x.append(float(r[key]))
            if not x:
                continue
            rows.append(
                dict(
                    name=name,
                    metric=k,
                    n=len(x),
                    mean=np.mean(x),
                    median=np.median(x),
                    std=np.std(x),
                    p95=np.percentile(x, 95),
                    maximum=np.max(x),
                    minimum=np.min(x),
                )
            )
    return rows


def composition(trials):
    """Exact fractions for admission and confirmed first jobs, no pooled sequential successes."""
    rows = []
    for mode in (
        "solo",
        "multiple",
        "by_id",
        "duplicate",
        "absent",
        "legacy",
        "mixed",
        "twin",
    ):
        eligible = [r for r in trials if r["mode"] == mode]
        for name in OBJECTS:
            sub = [r for r in eligible if r["name"] == name]
            if not sub:
                continue
            for metric in (
                "selected",
                "plan",
                "hold",
                "complete",
                "strict_complete",
                "first_ok",
            ):
                if metric == "first_ok" and mode not in ("mixed", "twin"):
                    continue
                if metric in ("hold", "complete", "strict_complete") and (
                    mode not in ("solo", "mixed", "twin") or name not in OBJECTS[:3]
                ):
                    continue
                if mode in ("mixed", "twin") and metric == "complete":
                    continue
                n = len(sub)
                hits = sum(ok(r, metric) for r in sub)
                p, l, h = wilson(hits, n)
                rows.append(
                    dict(
                        mode=mode,
                        name=name,
                        metric=metric,
                        n=n,
                        hits=hits,
                        percent=p * 100,
                        lo95_percent=l * 100,
                        hi95_percent=h * 100,
                    )
                )
    return rows


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = next(
        (
            f.name
            for f in font_manager.fontManager.ttflist
            if f.name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic")
        ),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "figure.dpi": 150,
            "axes.titleweight": "bold",
            "text.color": "#19323e",
            "axes.labelcolor": "#19323e",
            "axes.titlecolor": "#19323e",
        }
    )
    return plt


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=150, facecolor="white", bbox_inches="tight")
    fig.clear()


def paired_plot(rows):
    plt = plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    for ax, (name, title, truth) in zip(
        axes, [("block", "큐브", 28), ("can", "원통", 24), ("brick", "직육면체", 22)]
    ):
        selection = [r for r in rows if r["name"] == name]
        delta = sum(x["change"] for x in selection)
        for row in selection:
            if not (row["old_width_mm"] and row["new_width_mm"]):
                continue
            ys = (
                np.array([float(row["old_width_mm"]), float(row["new_width_mm"])])
                - truth
            )
            ax.plot([0, 1], ys, "-", color="#c5cdd5", lw=1.2)
            for j, k in enumerate(("old_hold", "new_hold")):
                passed = int(row[k])
                ax.scatter(
                    j,
                    ys[j],
                    c="#058378" if passed else "#c54733",
                    s=29,
                    zorder=2,
                    marker="o" if passed else "x",
                )
        ax.axhline(0, color="#3e5263", ls=":", lw=1.0)
        ax.set(
            xticks=[0, 1],
            xticklabels=["기존", "보완"],
            xlim=(-0.3, 1.3),
            title=f"{title}   유지 {delta:+}건",
        )
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("폐쇄축 폭 추정 오차 (mm)")
    fig.suptitle(
        "개발 10쌍씩  |  같은 배치의 폭 추정과 2초 유지 판정    ● 통과   × 미통과",
        fontsize=13,
    )
    fig.supxlabel(
        "두 조건에서 모두 폭이 측정된 사례만 연결. 통과 건수의 차이는 전체 10쌍 기준.",
        fontsize=10,
    )
    save(fig, "paired")


def overview(trials):
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    cols = (
        "selected",
        "plan",
        "approach",
        "down",
        "bilateral",
        "hold",
        "transfer",
        "opened",
        "withdraw",
        "seated",
        "home",
        "complete",
        "strict_complete",
    )
    named = (
        "선택",
        "계획",
        "접근",
        "하강",
        "양측",
        "유지",
        "운반",
        "개방",
        "후퇴",
        "안착",
        "HOME",
        "완료",
        "엄격",
    )
    grid = np.zeros((len(OBJECTS), len(cols)))
    for i, name in enumerate(OBJECTS):
        rows = [r for r in trials if r["mode"] == "solo" and r["name"] == name]
        assert len(rows) == 30
        for j, k in enumerate(cols):
            grid[i, j] = sum(ok(r, k) for r in rows)
            if (
                j > 1
                and name
                not in (
                    "block",
                    "can",
                    "brick",
                    "glasses",
                    "pen",
                    "yellow_tube",
                    "dark_case",
                    "pink_bar",
                )
                or j > 2
                and name not in OBJECTS[:3]
            ):
                grid[i, j] = np.nan
    cmap = plt.colormaps["BuGn"].copy()
    cmap.set_bad("#edeff2")
    ax.imshow(grid, aspect="auto", vmin=0, vmax=30, cmap=cmap)
    for i, j in np.ndindex(grid.shape):
        k = grid[i, j]
        ax.text(
            j,
            i,
            "–" if np.isnan(k) else str(int(k)),
            ha="center",
            va="center",
            color="white" if k > 18 else "#9aa6ac" if np.isnan(k) else "#213743",
            fontsize=9.5,
        )
    ax.set(
        yticks=np.arange(len(OBJECTS)),
        yticklabels=OBJECTS,
        xticks=np.arange(len(cols)),
        xticklabels=named,
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title(
        "독립 장면 510개   |   단독 물체별 30회 중 각 기준을 충족한 횟수",
        loc="left",
        pad=16,
    )
    ax.set_xlabel(
        "회색은 물리 진입 보류.  전체 완료에는 30초 이내 센서 확인과 HOME 복귀가 필요하다.",
        labelpad=10,
    )
    save(fig, "funnel")


def selection(trials, matches):
    plt = plot_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    labels = OBJECTS[:4]
    cols = labels + ("other", "missing")
    counts = np.zeros((4, 6), dtype=int)
    for row in matches:
        if row["mode"] == "multiple" and row["truth"] in labels:
            obs = row["label"]
            j = cols.index(obs) if obs in labels else (5 if obs == "-" else 4)
            counts[labels.index(row["truth"]), j] += 1
    ax.imshow(counts, cmap="Blues", aspect="auto", vmin=0, vmax=120)
    for i, j in np.ndindex(counts.shape):
        ax.text(
            j,
            i,
            str(counts[i, j]),
            ha="center",
            va="center",
            color="white" if counts[i, j] > 60 else "#20343d",
        )
    ax.set(
        xticks=range(6),
        xticklabels=cols,
        yticks=range(4),
        yticklabels=labels,
        ylabel="배치한 물체",
        xlabel="마지막 깊이 관측에서 추정한 물체",
        title="4종 동시 관측   |   120장면, 총 480개",
    )
    ax.tick_params(axis="x", rotation=25)
    ax.spines[:].set_visible(False)
    x = np.arange(4)
    for j, (k, title, color) in enumerate(
        [("selected", "지정 선택", "#158176"), ("plan", "접근 승인", "#32638f")]
    ):
        vals = [
            sum(ok(r, k) for r in trials if r["mode"] == "multiple" and r["name"] == n)
            for n in labels
        ]
        bars = bx.bar(x + (j - 0.5) * 0.34, vals, width=0.34, label=title, color=color)
        bx.bar_label(bars, padding=2)
    bx.legend(loc="upper right", frameon=False, ncols=2)
    bx.set(
        ylim=(0, 37),
        yticks=(0, 10, 20, 30),
        xticks=x,
        xticklabels=labels,
        ylabel="지정 조건별 30회 중 통과 수",
        title="물체 지정부터 접근 계획까지",
    )
    bx.set_xlabel("4종 장면에서는 관절 명령을 보내지 않았다.")
    save(fig, "selection")


def sequences(trials):
    rows = [r for r in trials if r["mode"] in ("mixed", "twin")]
    plt = plot_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    ks = (
        "selected",
        "approach",
        "hold",
        "seated",
        "home",
        "first_ok",
        "second_dispatch",
    )
    x = np.arange(len(ks))
    for j, (m, ttl, c) in enumerate(
        [("mixed", "큐브 + 원통", "#266d97"), ("twin", "동일 큐브 2개", "#128473")]
    ):
        vals = [sum(ok(r, k) for r in rows if r["mode"] == m) for k in ks]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, width=0.36, color=c, label=ttl)
        ax.bar_label(bars, padding=1)
    ax.legend(loc="upper right", frameon=False, ncols=2, fontsize=9)
    ax.set(
        ylim=(0, 13),
        yticks=[0, 5, 10],
        xticks=x,
        xticklabels=["선택", "접근", "유지", "안착", "복귀", "첫 작업", "둘째 출발"],
        ylabel="조건별 10장면 중 통과 수",
        title="두 물체 장면의 첫 작업 개발 시험",
    )
    values = [float(r["retained_n"]) for r in rows if r.get("retained_n")]
    bx.scatter(np.arange(1, len(values) + 1), values, s=30, c="#147b72", zorder=3)
    for h, s, color in (
        (0.02, "기존 운반 한도 0.02 N", "#d4553c"),
        (0.06, "기존 영점 한도 0.06 N", "#967119"),
    ):
        bx.axhline(h, ls="--", color=color, lw=1.3, label=s)
    bx.set(
        ylim=(-0.005, 0.31),
        xlabel="복귀 후 재관측 번호",
        ylabel="직전 30프레임 평균 하중 (N)",
        title="첫 작업이 끝난 통의 잔류 하중",
    )
    bx.legend(loc="center left", frameon=False)
    save(fig, "occupied")


def signals():
    from phase09_fleet_viewer import read as archive

    data = archive()
    plt = plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.5), layout="constrained")
    for i, name in enumerate(OBJECTS[:3]):
        options = [
            s
            for s, r in data.items()
            if str(r["request"]) == name
            and str(r["mode"]) == "solo"
            and int(r["version"]) == 3
            and int(r["success"])
        ]
        if not options:
            axes[i, 0].set_title(f"{name}  완료 기록 없음")
            continue
        seed = options[0]
        r = data[seed]
        t = r["time"]
        m = list(r["names"]).index(name)
        axes[i, 0].plot(t, r["xyz"][:, m, 2] * 1000, c="#187465")
        axes[i, 0].set(ylabel=f"{name}\n#{seed}", ylim=(0, 140))
        for j, (key, c) in enumerate([("고정", "#274e82"), ("가동", "#cd6322")]):
            axes[i, 1].plot(t[:-1], r["force"][:, j], label=key, color=c, lw=1.3)
        for ax in axes[i]:
            ax.set(xlim=(0, 30))
            for event in ("GRASP", "TRANSPORT", "RELEASE", "RETURN_HOME"):
                times = t[r["state"] == event]
                if len(times):
                    ax.axvspan(times[0], times[-1], color="#c4d2e0", alpha=0.28)
            if i == 2:
                ax.set_xlabel("모의 시간 (초)")
    axes[0, 0].set_title("물체 중심 높이 (mm)")
    axes[0, 1].set_title("패드 법선력 표본 (N)")
    axes[0, 1].legend(loc="upper right", frameon=False, ncols=2)
    fig.suptitle(
        "독립 평가 완료 사례  |  음영은 폐쇄, 운반, 개방, 복귀 구간", fontsize=13
    )
    save(fig, "motion")


def diagnose(base):
    """Additional read-only development diagnostics. No changes to the held-out metrics."""
    src = base / "out4"
    card, index, nb = sources(base, 4)
    files = (
        "clearance.json",
        "clearance.csv",
        "counterpart.csv",
        "offending_contact.csv",
    )
    meta = json.loads((src / files[0]).read_text())
    for name, digest in meta["sources"].items():
        assert index[name] == digest == fingerprint(ROOT / "research" / name)
    source = {
        r["seed"]: r
        for mode in ("shape", "test")
        for r in read(OUT / (mode + "_trials.csv"))
    }
    follow = read(src / files[1])
    (partner,) = read(src / files[2])
    assert {int(r["seed"]) for r in follow} == set(range(3200100, 3200110))
    assert len(follow) == 10 and int(partner["seed"]) == 3203105
    assert meta["n"] == len(follow) + 1
    for r in [*follow, partner]:
        before = source[r["seed"]]
        for k in (
            "scene",
            "reason",
            "steps",
            "complete",
            "strict_complete",
            "opened",
            "plan",
            "hold",
            "drop",
            "collision",
            "withdraw",
            "peak",
        ):
            assert r.get(k, "") == before[k], (r["seed"], k)
        if ok(r, "opened"):
            np.testing.assert_allclose(
                float(r["pred_body"]), float(before["pred_body"]), atol=1.0e-7
            )
    for k in files:
        shutil.copyfile(src / k, OUT / k)
    subset = [r for r in follow if ok(r, "opened")]
    names = [
        "measured",
        "size_only",
        "center_only",
        "corrected",
        "box",
        "cylinder",
        "true_pose",
    ]
    grid = np.array([[float(r[k + "_mm"]) for k in names] for r in subset])
    threshold = np.array([float(r["margin_mm"]) for r in subset])
    dump(
        OUT / "diagnostic.json",
        dict(
            version=4,
            slug=SLUG,
            cells=nb,
            docker=card["docker_image"],
            private=card["is_private"],
            gpu=card["enable_gpu"],
            internet=card["enable_internet"],
            paired=len(follow) + 1,
            excluded_from_verdict=["box","cylinder","true_pose"],
            opened=len(grid),
            sources=meta["sources"],
            files={k: fingerprint(src / k) for k in files},
            over_margin=dict(zip(names, map(int, (grid > threshold[:, None]).sum(0)))),
            median=dict(zip(names, np.median(grid, axis=0).tolist())),
        ),
    )
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for i, r in enumerate(subset):
        ax.plot(
            np.arange(len(names)),
            np.where(np.arange(len(names)) == 4, np.nan, grid[i]),
            color=("#c15344" if ok(r, "alarm") else "#27716b"),
            lw=1.15,
            alpha=0.78,
            marker="o",
            markersize=3.6,
        )
    ax.axhspan(threshold.min(), threshold.max(), color="#536477", zorder=0)
    ax.axhline(np.median(threshold), linestyle="--", color="#536477", lw=1)
    ax.axvline(3.5, color="#aaaaaa", ls=":", lw=1)
    ax.set(
        xticks=np.arange(len(names)),
        xticklabels=[
            "기존 추정",
            "크기 교체",
            "중심 교체",
            "둘 다 교체",
            "박스 원시값 (무효)",
            "직립 원통",
            "실제 자세",
        ],
        title="원통을 해제한 개발 장면 7개   |   동일한 후퇴 예측에서 몸체 여유를 다시 계산",
        ylabel="전 구간 최소 간격 (mm)",
        xlabel="앞 네 조건은 보수적 투영 검사, 뒤 세 조건은 거리 함수 진단.  붉은색은 기존 거부, 청록색은 승인, 점선은 몸체 한도.",
    )
    save(fig, "clearance")


def report(base):
    OUT.mkdir(exist_ok=True, parents=True)
    FIG.mkdir(exist_ok=True, parents=True)
    data = [load_run(base, v) for v in SPLITS]
    dev, shape, test = [r[0] for r in data]
    assert {r["scene"] for r in test}.isdisjoint({r["scene"] for r in dev})
    assert set(r["seed"] for r in test).isdisjoint(r["seed"] for r in dev)
    for path in ROOT.glob("results/phase09-*/trials.csv"):
        if "fleet" not in str(path):
            old = {int(x["seed"]) for x in read(path) if x.get("seed", "").isdigit()}
            assert not (old - set(HISTORICAL)) & {int(r["seed"]) for r in test + dev}
    pairs = pairing(dev, shape)
    instances = instance_matches(base, data[-1])
    rows = [x for group in data for x in group[-1]]
    datasets = [group[3] for group in data]
    write(OUT / "stages.csv", rows)
    write(OUT / "paired.csv", pairs)
    write(OUT / "instances.csv", instances)
    write(OUT / "angles.csv", orientation(base, test))
    write(OUT / "statistics.csv", statistics(test))
    write(OUT / "rates.csv", composition(test))
    stops = []
    for v, trials in enumerate((dev, shape, test), 1):
        reasons = Counter((r["mode"], r["name"], r["reason"]) for r in trials)
        stops.extend(
            dict(version=v, mode=m, name=n, reason=reason, n=k)
            for (m, n, reason), k in sorted(reasons.items())
        )
    write(OUT / "endpoints.csv", stops)
    listing = pack(base, [dev, shape, test])
    count = Counter(r["mode"] for r in test)
    summary = {}
    for mode in count:
        group = [r for r in test if r["mode"] == mode]
        summary[mode] = dict(
            n=len(group),
            endpoints=Counter(r["reason"] for r in group),
            totals={
                k: sum(ok(r, k) for r in group)
                for k in (
                    *STAGES,
                    "collision",
                    "unexpected",
                    "wrong",
                    "drop",
                    "first_ok",
                    "second_dispatch",
                )
            },
            wall_s=sum(float(r["elapsed"]) for r in group),
        )
    dump(
        OUT / "summary.json",
        dict(
            runs=datasets,
            groups=summary,
            replay_sha256=fingerprint(FIG / "replay.zip"),
            clips=len(listing),
        ),
    )
    paired_plot(pairs)
    overview(test)
    selection(test, instances)
    sequences(test)
    signals()
    if (base / "out4").is_dir():
        diagnose(base)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
