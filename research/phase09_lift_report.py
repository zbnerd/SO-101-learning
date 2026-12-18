"""Analyse retrieved Kaggle metrics only. No model fitting or simulator execution.

Use --output DIR for the versioned CSV/JSON downloads (full traces are not committed).
With no arguments redraw from the committed video excerpts and tables.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/phase09-lift-v1"
FIG = ROOT/"figures/phase09/lift"
SPLITS = ("validation", "regression", "stress", "test")
COLORS = ("#147d83", "#cb582c", "#395786", "#916742")
METHODS = ("opening", "adaptive")


def interval(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.95996398454
    p = k/n
    centre = (p + z*z/(2*n))/(1+z*z/n)
    span = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., centre-span), min(1., centre+span)


def collect(src):
    samples = []
    for split in SPLITS:
        for suffix in (".json", "_trials.csv", "_negatives.csv"):
            copyfile(src/(split+suffix), OUT/(split+suffix))
        video = src/(split+"_comparison.json")
        if not video.exists():
            continue
        copyfile(video, OUT/video.name)
        frames = pd.read_csv(src/(split+"_trace.csv"))
        for clip in json.loads(video.read_text())["checked"]:
            rows = frames.loc[(frames.seed == clip["seed"]) & (frames.method == clip["method"])
                              & (frames.condition == clip["condition"])]
            assert len(rows) == clip["frames"]
            samples.append(rows.assign(split=split))
    pd.concat(samples).to_csv(OUT/"sequence.csv", index=False, float_format="%.10g")


def summaries():
    counts, statistics, rates = [], [], []
    for split in SPLITS:
        outcomes = pd.read_csv(OUT/(split+"_trials.csv"))
        controls = pd.read_csv(OUT/(split+"_negatives.csv"))
        for (method, condition), group in outcomes.groupby(["method","condition"], sort=False):
            g = group[group.permit == 1]
            tag = dict(split=split, method=method, condition=condition)
            neg = controls[(controls.method == method) & (controls.condition == condition)]
            single = neg[neg.kind == "unilateral_frames"]
            n = len(group)
            k = len(g)
            row = dict(**tag, attempts=n)
            for key in ("started","down","classified","hit","qualified","permit","lift","hold",
                        "pipeline","legacy25","collision","wrong","overload","safety_stop",
                        "free5","free10","slip","rotated","drop"):
                row[key] = int(group[key].sum())
            judged = group[group.classified == 1]
            row.update(recontact=int((g.recontacts>0).sum()), lost=int((g.lost_samples>0).sum()),
                       judged=int(((judged.decision=="bilateral_candidate") == (judged.hit==1)).sum()),
                       slipped_no_alarm=int(((g.slip==1) & (g.safety_stop==0)).sum()),
                       held_failed_9i=int(((g.hold==1) & (g.qualified==0)).sum()),
                       false_permit=int((g.hit==0).sum()), empty_n=int((neg.kind=="empty_fixture").sum()),
                       masked_n=int(neg.kind.str.startswith("mute").sum()),
                       negative_errors=int((neg.decision=="bilateral_candidate").sum()),
                       one_sided_n=int(single["count"].sum()), one_sided_errors=int(single.grants.sum()))
            counts.append(row)
            for name, value, denom in [
                    ("contact_accuracy",row["judged"],row["classified"]),
                    ("permit", k, n), ("lift",row["lift"],n), ("hold",row["hold"],n),
                    ("pipeline",row["pipeline"],n), ("lift_given_permit",row["lift"],k),
                    ("hold_given_permit",row["hold"],k), ("hold_given_lift",row["hold"],row["lift"]),
                    ("unconfirmed_given_permit",row["false_permit"],k),
                    ("slip_given_permit",row["slip"],k), ("drop_given_permit",row["drop"],k),
                    ("collision",row["collision"],n), ("wrong",row["wrong"],n)]:
                lo, hi = interval(value, denom)
                rates.append(dict(**tag, metric=name, numerator=value, denominator=denom,
                                  rate=value/denom if denom else np.nan, low95=lo, high95=hi))
            for field in ("push_mm","peak_n","ascent_mm","final_mm","rise5_mm","rise10_mm",
                          "release_tcp_mm","hold_min_mm","tcp_error_mm","lateral_max","tilt_max",
                          "slip_max","turn_max","drawdown_mm","max_n","min_n","mean_left_n",
                          "mean_right_n","mean_left_t","mean_right_t","mean_normal_z","mean_tangent_z",
                          "mean_limit_n","mean_load_n","max_load_n","balance_max_n","max_az","max_v",
                          "max_a","cmd_v","cmd_a","cmd_jerk","hold_s","sim_end_s","wall_s"):
                values = group[field].dropna()
                if len(values):
                    statistics.append(dict(**tag, field=field, n=len(values), mean=values.mean(),
                                      median=values.median(), sd=values.std(), p95=values.quantile(.95),
                                      maximum=values.max()))
    for name, rows in (("summary",counts),("statistics",statistics),("rates",rates)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"), index=False, float_format="%.10g")
    return pd.DataFrame(counts)


def matched():
    """Pair within seed. Do not impute force or displacement when a stage was never reached."""
    d = pd.read_csv(OUT/"test_trials.csv")
    a, b = [d[d.method==method].set_index("seed").sort_index() for method in METHODS]
    assert a.index.equals(b.index) and a.index.is_unique
    both = (a.permit==1) & (b.permit==1)
    delta = pd.DataFrame({"both_ran":both.astype(int)},index=a.index)
    for k in ("qualified","permit","lift","hold","pipeline"):
        delta[k+"_B_minus_A"] = b[k]-a[k]
    for k in ("push_mm","peak_n","max_n","slip_max","turn_max","mean_limit_n","tcp_error_mm"):
        delta[k+"_B_minus_A"] = (b[k]-a[k]).where(both)
    delta.to_csv(OUT/"paired.csv",float_format="%.10g")


def finish(fig, title, subtitle, name):
    fig.suptitle(title, x=.075, ha="left", y=.977, fontsize=17, fontweight="bold")
    fig.text(.075, .903, subtitle, fontsize=10, color="#516172")
    fig.subplots_adjust(left=.08, right=.966, top=.80, bottom=.105, hspace=.60, wspace=.25)
    fig.savefig(FIG/(name+".png"), dpi=145, facecolor="white")
    plt.close(fig)


def decorate(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=9)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#e6e9ec", lw=.8)
    ax.set_axisbelow(True)


def paired(frames, keys, title, note, name):
    fig, axes = plt.subplots(2,2,figsize=(12,7.7))
    for ax, (key, caption, unit) in zip(axes.flat, keys):
        for i, (method, rows) in enumerate(frames.groupby("method",sort=False)):
            x = rows.t.to_numpy()
            y = rows[key].to_numpy() if isinstance(key,str) else key(rows)
            ax.plot(x, y, lw=1.7, color=COLORS[i], label=method)
        ax.axvline(2, ls="--", color="#647789", lw=1)
        ax.set(xlabel="경과 시간 (s)", xlim=(0,4))
        decorate(ax, caption, unit)
        ax.legend(frameon=False, fontsize=9)
    finish(fig,title,note,name)


def graphs(summary):
    FIG.mkdir(parents=True, exist_ok=True)
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic",
                           "Noto Sans CJK SC","Malgun Gothic") if n in names), "sans-serif")
    plt.rcParams.update({"font.family":font, "axes.unicode_minus":False, "axes.spines.top":False,
                         "axes.spines.right":False,"font.size":10,"axes.labelsize":9,
                         "text.color":"#19324a","axes.labelcolor":"#41526a","axes.edgecolor":"#bec8cc"})
    frames = pd.read_csv(OUT/"sequence.csv")
    test = frames[frames.split=="test"].sort_values(["method","frame"], ascending=[False,True])
    seed = test.seed.iloc[0]
    note = f"독립 시험 시드 {seed}   /   30Hz 관측   /   세로 점선부터 2초 유지   /   좌우는 패드 구분"
    paired(test, [("left_n","왼쪽 패드 법선력","N"),("right_n","오른쪽 패드 법선력","N"),
                  ("jaw","실제 집게 관절각","rad"),("gap_mm","패드 간 최단거리","mm")],
           "폐쇄 명령을 그대로 유지한 두 집게의 응답", note, "forces")
    paired(test, [("slip_mm","손목 기준 상대 이동","mm"),("turn_deg","손목 기준 상대 회전","°"),
                  (lambda r:np.gradient(r.height_mm,r.t),"큐브 상승 속도","mm/s"),
                  (lambda r:np.gradient(np.gradient(r.height_mm,r.t),r.t),"큐브 상승 가속도","mm/s²")],
           "상승과 정지 중 큐브가 얼마나 움직였나", note+"   /   미분은 프레임 차분", "motion")
    fig, axes = plt.subplots(2,2,figsize=(12,7.7))
    for i, (method, rows) in enumerate(test.groupby("method",sort=False)):
        for ax, cols, title, unit in [(axes[0,i], ("tcp_mm","height_mm"),"TCP와 큐브 높이 변화","mm"),
                                      (axes[1,i], ("load_n","tangent_z"),"필요 하중과 접선력 수직 성분","N")]:
            for j, field in enumerate(cols):
                ax.plot(rows.t, rows[field], color=COLORS[j], lw=2 if j==0 else 1.6,
                        ls="-" if j==0 else "--", label=field)
            ax.axvline(2, color="#647789", ls=":", lw=1)
            ax.legend(frameon=False)
            ax.set_xlabel("경과 시간 (s)")
            decorate(ax, method+"   /   "+title,unit)
    finish(fig, "큐브의 상승과 수직 하중", note+"   /   하중에는 순간 가속도 포함", "height")
    fig, axes = plt.subplots(1,2,figsize=(12,5.8))
    b = summary[summary.split=="test"].set_index("method").loc[list(METHODS)]
    for i, (method, row) in enumerate(b.iterrows()):
        y = row[["permit","lift","hold","pipeline"]].astype(float).to_numpy()/row.attempts
        bar = axes[0].bar(np.arange(4)+.36*(i-.5), y, .35, color=COLORS[i],label=method)
        axes[0].bar_label(bar, labels=[f"{v:.0%}" for v in y], padding=3, fontsize=9)
    axes[0].set(xticks=range(4), xticklabels=["상승 허가","상승","유지","전 단계"], ylim=(0,1.25))
    axes[0].legend(ncol=2, loc="upper center",frameon=False)
    decorate(axes[0],"독립 시험  /  각 30배치","비율")
    d = pd.read_csv(OUT/"test_trials.csv")
    failed = d[d.pipeline==0].copy()
    failed["reason"] = failed.result.replace({"held":"밀림만 초과","recontact":"재접촉 포함",
                                               "scene":"장면 보류","unconfirmed":"초기 미확인"})
    counts = pd.crosstab(failed.reason, failed.method).reindex(columns=METHODS,fill_value=0)
    if len(counts):
        counts.plot.barh(ax=axes[1],color=COLORS[:2],legend=False, width=.72)
    axes[1].set_xlabel("건수")
    axes[1].set_xticks(range(int(counts.max().max())+1))
    decorate(axes[1],"전 단계 미통과 원인","")
    finish(fig, "큐브 최초 인식부터 공중 정지까지", "같은 배치에서 폐쇄 규칙만 변경   /   전 단계는 기존 9i 합격까지 요구", "outcomes")

    fig, axes = plt.subplots(1,2,figsize=(12,5.8))
    stress = summary[summary.split=="stress"].set_index("condition")
    names = ["base","slow","fast","heavy","low","slick","bias"]
    labels = ["기본","3초","1.5초","104g","μ 0.10","μ 0.025","+3mm"]
    for i,k in enumerate(("lift","hold")):
        y = stress.loc[names,k].to_numpy()
        rects = axes[0].bar(np.arange(7)+.38*(i-.5), y,.36,color=COLORS[i], label=("상승","유지")[i])
        axes[0].bar_label(rects, padding=3)
    axes[0].set(xticks=range(7),xticklabels=labels,ylim=(0,5.1))
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(ncol=2,frameon=False,loc="upper center")
    decorate(axes[0],"조건별 성공 건수  /  분모 4","건수")
    for i, (setting, rows) in enumerate(frames[frames.split=="stress"].groupby("condition",sort=False)):
        axes[1].plot(rows.t,rows.slip_mm,label=setting,color=COLORS[i],lw=2)
    axes[1].axhline(2,ls="--",color=COLORS[2],label="2 mm")
    axes[1].legend(frameon=False)
    axes[1].set_xlabel("경과 시간 (s)")
    decorate(axes[1],"같은 배치에서의 상대 이동","mm")
    finish(fig, "질량, 마찰, 상승 시간과 관측값을 하나씩 변경",
           "관측 폭 방식   /   소표본 진단   /   센서 경보로 중단하면 그 시점까지만 표시", "stress")
    slip = frames[(frames.split=="stress") & (frames.condition=="slick")]
    alarm = slip.t.iloc[-1]
    cross = slip[slip.slip_mm>2].t.iloc[0]
    fig, axes = plt.subplots(2,2,figsize=(12,7.7))
    for ax, title, cols, labels, unit in [
            (axes[0,0],"수직 이동",["tcp_mm","height_mm"],["TCP","큐브"],"mm"),
            (axes[0,1],"수직 하중과 마찰 상한",["load_n","limit_n"],["필요 하중","마찰 상한"],"N"),
            (axes[1,0],"양쪽 패드 법선력",["left_n","right_n"],["왼쪽","오른쪽"],"N"),
            (axes[1,1],"고정 턱 기준 상대 이동",["slip_mm"],["상대 이동"],"mm")]:
        for j, key in enumerate(cols):
            ax.plot(slip.t,slip[key],marker=".",color=COLORS[j],label=labels[j])
        ax.axvline(cross, color=COLORS[2],ls="--",lw=1)
        ax.axvline(alarm, color=COLORS[1],ls=":",lw=1.5)
        ax.set(xlabel="상승 시작 후 (s)",xlim=(0,.50))
        decorate(ax,title,unit)
        ax.legend(frameon=False,fontsize=9,loc="upper left")
    axes[0,1].legend(frameon=False, fontsize=9, loc="lower left")
    axes[1,1].axhline(2,color=COLORS[2],alpha=.45)
    finish(fig, "두 패드가 모두 눌려도 큐브가 미끄러졌다",
           f"시드 {slip.seed.iloc[0]}   /   μ = 0.025   /   파란 점선은 2mm 초과 최초 관측   /   주황 점선은 안전 정지",
           "friction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        collect(args.output)
    matched()
    graphs(summaries())
