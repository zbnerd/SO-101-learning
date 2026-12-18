"""Rebuild the paired 9p diagnostics from the archived Kaggle CSVs."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-goal-contact-v1"
OUT = ROOT/"figures/phase09/goal"
INK, BLUE, TEAL, RUST = "#15334b", "#385bb5", "#007f79", "#ba4529"


def table(name):
    return pd.read_csv(DATA/(name+".csv"))


def canvas(title):
    fig, axes = plt.subplots(1,2,figsize=(13,5.3))
    fig.subplots_adjust(top=.775,bottom=.19,wspace=.27,left=.081,right=.978)
    fig.suptitle(title,x=.043,ha="left",fontsize=18,fontweight="bold",y=.95)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce5ec")
        ax.tick_params(length=0,pad=7)
        ax.axhline(0,color="#849cad",lw=.9)
    return fig, axes


def save(fig,name,note):
    fig.text(.045,.036,note,color="#405b74",fontsize=10)
    fig.savefig(OUT/(name+".png"),dpi=154)
    plt.close(fig)


def contrasts():
    trials = table("height_trials")
    trial = trials[trials["mode"]=="goal"].set_index("seed").sort_index()
    events = pd.concat([table("height_events"),table("swap_events")])
    base = events[events["mode"]=="fsm"].set_index(["seed","event"])
    goal = events[events["mode"]=="goal"].set_index(["seed","event"])
    diff = goal[["dz_mm","cube_z_mm","tcp_z_mm","reach_mm"]]-base[["dz_mm","cube_z_mm","tcp_z_mm","reach_mm"]]
    for event in ("DESCEND","GRASP","TRANSPORT","PLACE"):
        trial = trial.join(diff.xs(event,level="event").add_prefix(event.lower()+"_delta_"))
    dz = events[events.event=="GRASP"].pivot(index="seed",columns="mode",values="dz_mm")
    for mode in ("lower","close"):
        trial[mode+"_delta_dz_mm"] = dz[mode]-dz.fsm
    trial["interaction_mm"] = dz.goal-dz.lower-dz.close+dz.fsm
    trial.to_csv(DATA/"paired.csv",float_format="%.9f")
    fig,(a,b) = canvas("Goal BC의 바닥 지지 실패 4건에서 상대 높이 차이는 폐쇄 중에 커졌다")
    a.set_title("같은 시드의 FSM 대비 큐브 상대 높이 (mm)")
    b.set_title("배치 하강 중 큐브와 바닥 사이 최소 간격 (mm)")
    cols = ["descend_delta_dz_mm","grasp_delta_dz_mm","transport_delta_dz_mm","place_delta_dz_mm"]
    colors = {"no_support":RUST,"withdraw_margin":BLUE,"완료":TEAL}
    labels = {"no_support":"지지 실패","withdraw_margin":"후퇴 보류","완료":"완료"}
    for reason,rows in trial.groupby(trial.reason.fillna("완료")):
        for j,(seed,r) in enumerate(rows.iterrows()):
            color = colors[reason]
            a.plot(range(4),r[cols].to_numpy(float),marker="o",ms=4,lw=1.5,alpha=.87,
                   color=color,label=labels[reason] if j==0 else None)
            b.bar(seed-2964000,r.min_bottom_mm,color=color,width=.72)
    a.set_xticks(range(4),["하강 끝","폐쇄 끝","운반 끝","배치 하강 끝"])
    a.legend(loc="lower right",fontsize=9,ncol=3,frameon=False)
    a.set_ylim(-.87,1.32)
    b.set_xticks(range(12),[f"{i:02d}" for i in range(12)])
    b.set_xlabel("시드 29640xx")
    save(fig,"height","왼쪽은 (큐브 중심 높이 − TCP 높이)의 차이. 오른쪽은 600 Hz에서 기울기까지 반영한 값. 양수면 바닥과 떨어져 있다.")


def size_control():
    rows = table("size_trials")
    summary = rows.groupby(["mm","policy"]).agg(
        attempts=("seed","size"),entered=("entered","sum"),closed=("full","sum"),
        both=("trigger","sum"),permitted=("permit","sum"),collision=("collision","sum"),
        median_command_rad=("command","median"),median_gap_mm=("after_mm","median"))
    sizes = sorted(rows.mm.unique())
    x = np.arange(len(sizes))
    fig,(a,b) = canvas("ACT 100이 집게만 제어한 경우 30 mm 큐브 5건 중 2건에서 양쪽 접촉을 확인하지 못했다")
    a.set_title("시드 6개 중 폐쇄 진입과 양쪽 접촉 (건)")
    a.bar(x,summary.xs("fsm",level=1).entered,.82,color="#d6e1ea",label="폐쇄 진입")
    b.set_title("시작과 종료 시점의 실제 패드 간격 (mm)")
    for k,policy in enumerate(("fsm","act")):
        label,color = (("FSM",BLUE),("ACT",RUST))[k]
        step = .18*(2*k-1)
        a.bar(x+step,summary.xs(policy,level=1).both,.32,color=color,label=label+" 접촉")
        ok = rows[(rows.policy==policy)&(rows.full==1)]
        for j,mm in enumerate([25,28,30]):
            selected = ok[ok.mm==mm].sort_values("seed")
            xx = mm+step*1.5+np.linspace(-.1,.1,len(selected))
            b.scatter(xx,selected.after_mm,s=42,facecolors="none",edgecolor=color,
                      linewidth=1.5,label=label+" 종료" if not j else None)
            if not k:
                b.scatter(mm,selected.before_mm.median(),color=INK,marker="_",s=250,
                          label="시작 중앙값" if not j else None)
    a.set_xticks(x,sizes)
    a.set_ylim(0,7.3)
    a.legend(ncol=3,frameon=False,fontsize=10,loc="upper center")
    b.set_xticks([25,28,30])
    b.set_xlim(24,31)
    b.set_ylim(19,45)
    b.legend(frameon=False,ncol=3,fontsize=9,loc="lower center")
    for ax in (a,b):
        ax.set_xlabel("큐브 한 변 (mm)")
    save(fig,"size","20·35 mm는 모두 대상 선택에서 보류했다. 점은 폐쇄를 끝낸 시도이며 같은 값이 겹친다. 인양과 안착은 시험하지 않았다.")
    return summary.reset_index().to_dict(orient="records")


def history_control():
    inputs = table("inputs").set_index("seed").sort_index()
    control = table("history_control").set_index("seed").sort_index()
    paired = table("paired").set_index("seed").sort_index()
    assert inputs.index.equals(control.index) and paired.index.equals(inputs.index)
    fig,(a,b) = canvas("폐쇄 시점의 관절 이력이 마지막 TCP 높이와 바닥 간격에 미친 영향")
    x = np.arange(len(inputs))
    a.set_title("하강 담당 변경에 따른 폐쇄 끝 TCP 높이 차이 (mm)")
    a.bar(x,inputs.history_mm,width=.62,color=BLUE,label="이력 기여량")
    a.scatter(x,inputs.measured_mm,color=INK,s=27,label="실제 높이 변화")
    a.set_ylim(-1.32,.78)
    a.legend(frameon=False,loc="upper right",ncol=2,fontsize=10)
    b.set_title("Goal BC의 배치 하강 중 최소 바닥 간격 (mm)")
    b.vlines(x,paired.min_bottom_mm,control.min_bottom_mm,color="#a4b5c7")
    b.scatter(x,paired.min_bottom_mm,color=RUST,s=44,label="관측 이력")
    b.scatter(x,control.min_bottom_mm,color=TEAL,marker="D",s=34,label="Train 평균 이력")
    b.margins(y=.24)
    b.legend(frameon=False,loc="upper left",ncol=2,fontsize=10)
    for ax in (a,b):
        ax.set_xticks(x,[str(s)[-2:] for s in inputs.index])
        ax.set_xlabel("시드 29640xx")
    save(fig,"history","왼쪽은 폐쇄 정책을 고정하고 하강을 FSM에서 Goal BC로 바꾼 차이. 오른쪽은 두 구간 모두 Goal BC를 사용하고 폐쇄 직전 이력만 바꾼 결과.")
    return dict(attempts=len(control),retained=int((control.complete*paired.complete).sum()),
                **{k:int(control[k].sum()) for k in ("complete","strict","collision","unexpected","drop")})


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    font = next(f.name for f in font_manager.fontManager.ttflist if f.name in
                ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic"))
    plt.rcParams.update({"font.family":font,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.unicode_minus":False,"font.size":11,
                         "axes.titleweight":"bold","axes.titlepad":14,"text.color":INK,
                         "axes.labelcolor":INK,"axes.edgecolor":"#c1cfdb"})
    contrasts()
    sizes = size_control()
    old = pd.read_csv(DATA.parent/"phase09-goal-v1/goal_test.csv")
    trials = pd.concat([old[old["mode"].isin(["goal","fsm"])],table("swap_trials")])
    fields = ["complete","strict","collision","unexpected","drop"]
    summary = trials.groupby("mode")[fields].sum().astype(int)
    summary["attempts"] = trials.groupby("mode").size()
    out = dict(scope="post-test diagnostics only",paired=summary.to_dict("index"),history=history_control(),
               sizes=json.loads(pd.DataFrame(sizes).to_json(orient="records")))
    (DATA/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
