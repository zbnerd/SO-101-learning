"""Audit the pinned Kaggle outputs and summarize paired effects. No checkpoint needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"results/phase09-scale-v1"
OUT = ROOT/"results/phase09-act-probe-v1"
FIG = ROOT/"figures/phase09/scale/act_probe.png"
NAMES = dict(base="ACT 100",freeze="첫 영상 고정",zero_history="변위 이력 제거",
             fsm_prefix="처음 1.5초 FSM",wrist="손목 회전만 FSM")
FIRST = 2951000


def write(data, filename):
    data.to_csv(OUT/filename,index=False,float_format="%.12g")


def contrasts(fixed):
    """Use distinct layouts as units. Compare positive minus negative, never across axes."""
    rows = []
    for (seed,k),scene in fixed.groupby(["seed","frame"]):
        assert len(scene)==14 and scene.history.nunique()==1
        base, = scene[scene.subject=="base"].to_dict("records")
        if k == 0:
            assert scene.history.iloc[0] == fixed.loc[fixed.frame==0,"history"].iloc[0]
        changed = scene[scene.mm!=0]
        for (subject,axis,offset),pair in changed.groupby(["subject","axis",changed.mm.abs()]):
            a,b = pair.sort_values("mm").to_dict("records")
            assert a["mm"]==-offset and b["mm"]==offset
            delta = b[f"d{axis}_mm"]-a[f"d{axis}_mm"]
            du = np.array([b[f"u{i}_rad"]-a[f"u{i}_rad"] for i in range(6)])
            rows.append(dict(seed=seed,frame=k,subject=subject,axis=axis,offset_mm=offset,
                             rgb_change=int(a["rgb"]!=b["rgb"]),command_change=int(a["goal"]!=b["goal"]),
                             rms_deg=np.degrees(np.sqrt(np.mean(du**2))),gap_delta_rad=du[5],
                             projected_mm=delta,positive=int(delta>0),negative=int(delta<0),
                             clipped=max(a["outside"],b["outside"])))
        assert base["rms_change_deg"]==0
    return pd.DataFrame(rows)


def closed(trials, frames):
    old = pd.read_csv(BASE/"act_100_trials.csv").query("mode=='raw' and control=='linear'").set_index("seed")
    prior = pd.read_csv(BASE/"act_100_frames.csv").query("control=='linear'")
    assert len(trials)==60 and not trials.duplicated(["seed","case"]).any()
    records = []
    for trial in trials.to_dict("records"):
        seed,case = trial["seed"],trial["case"]
        f = frames[(frames.seed==seed)&(frames.case==case)].sort_values("frame")
        assert list(f.frame)==list(range(trial["frames"]))
        if case == "base":
            for key in ["initial","first_rgb","first_target"]:
                assert old.loc[seed,key]==trial[key], (seed,key)
            subset = prior[(prior.seed==seed)&(prior.frame<180)]
            for key in ("gap_rad","distance_mm","delta_deg"):
                np.testing.assert_allclose(f.set_index("frame").loc[subset.frame,key], subset[key],
                                           rtol=0,atol=1.e-7)
        if case=="absent":
            assert f.after_distance_mm.isna().all()
        if case=="fsm_prefix":
            assert trial["history_error_rad"]<1e-6
        g = f[f.after_gap_rad<.4]
        trial.update(min_mm=f.after_distance_mm.min(),gap_min_rad=f.after_gap_rad.min(),
                     first_close_s=g.after_s.iloc[0] if len(g) else np.nan,
                     distance_at_close_mm=g.after_distance_mm.iloc[0] if len(g) else np.nan)
        records.append(trial)
    return pd.DataFrame(records)


def charts(pairs, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = next((f.name for f in font_manager.fontManager.ttflist if f.name in
                 ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic")), "DejaVu Sans")
    plt.rcParams.update({"font.family":font,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.unicode_minus":False,"axes.titleweight":"bold",
                         "axes.titlepad":12,"text.color":"#152E47","axes.labelcolor":"#152E47"})
    fig,axes = plt.subplots(2,2,figsize=(13,9))
    axes = axes.ravel()
    for ax in axes:
        ax.grid(axis="y",alpha=.23)
        ax.set_axisbelow(True)
    a = axes[0]
    home = pairs[pairs.frame==0]
    data = []
    for item,offset in (("cube",4),("cube",30),("bin",30)):
        for axis in "xy":
            d = home[(home.subject==item)&(home.offset_mm==offset)&(home.axis==axis)]
            data.append(d)
    a.axhline(0,color="#738595",lw=1)
    for i,d in enumerate(data):
        color = "#3369A3" if i<4 else "#A15A10"
        a.scatter(i+np.linspace(-.14,.14,len(d)),d.projected_mm*1000,s=15,alpha=.5,color=color)
        a.plot([i-.22,i+.22],[d.projected_mm.median()*1000]*2,c="#162C40",lw=2.5)
    a.set_xticks(range(6),["큐브 X\n±4","큐브 Y\n±4","큐브 X\n±30","큐브 Y\n±30","통 X\n±30","통 Y\n±30"])
    a.set_title("같은 초기 자세에서 한 축만 변경",loc="left")
    a.set_ylabel("양쪽 명령의 TCP 목표 차이 (μm)")
    a.set_xlabel("이동 대상과 축 · 기준점에서 이동량 (mm)")
    b = axes[1]
    horizontal = curve.pivot(index=["seed","frame"],columns="case",values="tcp_x_mm")
    for subject,label,color in [("cube","큐브만 이동","#3369A3"),("bin","통만 이동","#A15A10")]:
        diff = horizontal[subject+"_plus"]-horizontal[subject+"_minus"]
        trend = diff.unstack("seed")
        time = (trend.index+1)/30
        b.fill_between(time,trend.min(axis=1).values,trend.max(axis=1).values,color=color,alpha=.13)
        b.plot(time,trend.median(axis=1),label=label,color=color,lw=2)
    b.axhline(0,color="#738595",lw=1)
    b.set_xlim(0,6)
    b.set_xlabel("시뮬레이션 시간 (초)")
    b.set_ylabel("TCP X 위치 차이 (mm)")
    b.set_title("X축으로 60mm 다른 배치의 실제 응답",loc="left")
    b.legend(frameon=False,loc="lower left")
    for case,color in zip(NAMES,["#172C4A","#AA6511","#008776","#AC3A4B","#756AB1"],strict=True):
        sub = curve[curve.case==case].groupby("frame")
        for ax,metric in zip(axes[2:],["after_distance_mm","after_gap_rad"],strict=True):
            y = sub[metric].median()
            y = y[sub.size()==6]
            ax.plot((y.index+1)/30,y,color=color,lw=2.2,label=NAMES[case],
                    ls="--" if case=="wrist" else "-")
            ax.set_xlabel("시뮬레이션 시간 (초)")
            ax.set_xlim(0,6)
    axes[2].set_title("동일 배치 6개의 접근 거리",loc="left")
    axes[2].set_ylabel("TCP와 큐브 중심 거리 중앙값 (mm)")
    axes[3].set_title("동일 시점의 집게 상태",loc="left")
    axes[3].set_ylabel("개구각 중앙값 (rad)")
    axes[3].axhline(.4,ls=":",lw=1,c="#6B7590")
    gap = curve[curve.case=="absent"].groupby("frame").after_gap_rad.median()
    axes[3].plot((gap.index+1)/30,gap,color="#47869C",ls=":",lw=2.5,label="큐브 제거")
    fig.legend(*axes[3].get_legend_handles_labels(),loc="lower center",ncol=6,
               frameon=False,bbox_to_anchor=(.5,.049))
    fig.suptitle("ACT 100   |   큐브 위치에 대한 반응과 접근 중 이탈",x=.04,y=.97,ha="left",
                 fontsize=17,weight="bold")
    fig.text(.04,.025,"위 왼쪽은 30개 배치의 점과 중앙값, 위 오른쪽은 6쌍의 중앙값과 범위. 아래는 기본 감시 조건이며 추가 감시가 거부한 이후도 포함한다.",fontsize=9)
    fig.tight_layout(rect=(.015,.087,.99,.953),w_pad=2,h_pad=2)
    fig.savefig(FIG,dpi=140)
    plt.close(fig)


def main(source):
    OUT.mkdir(exist_ok=True)
    meta = json.loads((source/"probe_runtime.json").read_text())
    train = json.loads((BASE/"training.json").read_text())
    assert meta["sha256"]==train["runs"]["act_100"]["sha256"]
    fixed,trials,frames = [pd.read_csv(source/f"probe_{s}.csv") for s in ("pairs","trials","frames")]
    assert fixed.groupby("frame").seed.nunique().to_dict()=={0:30,45:6,120:6}
    pairs = contrasts(fixed)
    summary = closed(trials,frames)
    write(pairs,"contrasts.csv")
    write(summary,"trials.csv")
    write(fixed[fixed.subject=="absent"][["seed","frame","top_pixels","wrist_pixels","rms_change_deg"]],
          "removed.csv")
    # Local compact metric series. The full 30 Hz table stays on Kaggle.
    curve = frames[(frames.frame+1)%3==0][["seed","case","frame","after_s","after_distance_mm",
                                         "after_gap_rad","tcp_x_mm","tcp_y_mm","tcp_z_mm"]]
    write(curve,"series.csv")
    meta["files"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(source.glob("probe_*")) if p.suffix in (".csv",".json")}
    (OUT/"runtime.json").write_text(json.dumps(meta,indent=2)+"\n")
    charts(pairs,curve)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    main(p.parse_args().source)
