"""Plot archived Kaggle metrics. No training, image inference or simulator calls."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"results/phase09-perception-v1"
OLD = ROOT/"results/phase09-hover-v2/cases.csv"
BLUE, GREEN, RED = "#345493", "#007c70", "#bc4845"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    curve = read(RUN/"learning.csv")
    metrics = json.loads((RUN/"detection.json").read_text())
    motion = read(RUN/"approach.csv")
    old = {int(r["seed"]): r for r in read(OLD)}
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.right": False,
                         "axes.spines.top": False, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.titlepad": 12})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    ax, ap, gate, xy = axes.ravel()
    for panel in axes.ravel():
        panel.grid(axis="y", alpha=.17)
        panel.set_axisbelow(True)
    epochs = [int(r["epoch"]) for r in curve]
    for key, label, color in (("train_loss", "Train", BLUE), ("validation_loss", "Validation", GREEN)):
        ax.semilogy(epochs, [float(r[key]) for r in curve], label=label, color=color, lw=2)
    ax.axvline(metrics["epoch"], color=RED, ls="--", label="선택 epoch", lw=1)
    ax.set(title="1   검출 손실과 선택 시점", xlabel="Epoch", ylabel="Loss (log)")
    ax.legend(frameon=False)
    ax2 = ax.twinx()
    ax2.plot(epochs, [float(r["val_macro_f1"]) for r in curve], color="#92549c", lw=1, marker=".")
    ax2.set(ylabel="Validation macro F1", ylim=(-.02, 1.05))
    ax2.yaxis.label.set_color("#92549c")
    x = np.arange(4)
    for method, label, color, dx in (("rgb", "RGB", BLUE, -.18), ("yolo", "YOLO", GREEN, .18)):
        score = metrics[method]["all"]
        y = [score[c][k] for c in ("cube", "bin") for k in ("f1", "ap50_95")]
        bars = ap.bar(x+dx, y, .35, color=color, label=label)
        ap.bar_label(bars, fmt="%.2f", fontsize=9)
    ap.set_xticks(x, ["큐브 F1", "큐브 AP", "통 F1", "통 AP"])
    ap.set(title="2   검출 Test 240장  ·  AP는 IoU 0.50–0.95", ylim=(0, 1.29))
    ap.legend(ncol=2, frameon=False, loc="upper left")
    audit = read(RUN/"permission_v2.csv")
    for key, label, color, dx in (("v1_", "대표색", BLUE, -.18), ("", "ExtraTrees", GREEN, .18)):
        def count(row):
            return any(row[key+s] == "allow" for s in ("solo", "paired"))
        y = [sum(count(r) for r in audit if r["kind"] == k) for k in ("single", "pair", "novel")]
        y += [sum(count(r) for r in audit if r["kind"] not in ("single", "pair", "novel"))]
        bars = gate.bar(x+dx, y, .35, color=color, label=label)
        gate.bar_label(bars)
    gate.set_xticks(x, ["단독 /30", "통 동반 /30", "새 거리 /30", "오허가 /150"])
    gate.set(title="3   별도 240장  ·  같은 영상에서 접근을 허용한 수", ylim=(0, 40))
    gate.legend(frameon=False, ncol=2, loc="upper left")
    for row in motion:
        if row["kind"] != "single":
            continue
        seed = int(row["seed"])
        rgb_error = float(old[seed]["final_xy_mm"])
        if row["success"] == "True":
            err = float(row["final_xy_mm"])
            xy.plot([seed, seed], [err, rgb_error], color="#bbc5d0", lw=.9)
            xy.scatter(seed, err, color=GREEN, s=17)
        else:
            xy.axvline(seed, color=RED, ls="--", lw=1)
            xy.text(seed+.4, 9, f"{seed} 보류", color=RED)
        xy.scatter(seed, rgb_error, color=BLUE, marker="x", s=24)
    xy.set(title="4   동일 배치 최종 수평 오차  ·  RGB × / YOLO+검사 ●",
           ylabel="TCP 오차 (mm)", xlabel="단독 배치 시드", ylim=(0, 11))
    fig.savefig(ROOT/"figures/phase09/perception.png", dpi=150)


if __name__ == "__main__":
    main()
