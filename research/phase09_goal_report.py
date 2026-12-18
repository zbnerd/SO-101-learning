"""Rebuild 9p comparisons from local tables of measured Kaggle results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-goal-v1"
OUT = ROOT/"figures/phase09/goal"
INK,BLUE,TEAL,ORANGE = "#15334b","#385bb5","#007f79","#c65d30"


def read(name):
    return pd.read_csv(DATA/(name+".csv"))


def chart():
    OUT.mkdir(exist_ok=True,parents=True)
    font = next(f.name for f in font_manager.fontManager.ttflist if f.name in
                ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic"))
    plt.rcParams.update({"font.family":font,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.unicode_minus":False,"font.size":11,
                         "axes.titleweight":"bold","axes.titlepad":14,"text.color":INK,
                         "axes.labelcolor":INK,"axes.edgecolor":"#c1cfdb"})

    def layout(title):
        fig,pair = plt.subplots(1,2,figsize=(12.8,5.1))
        fig.subplots_adjust(top=.75,bottom=.18,wspace=.26,left=.075,right=.978)
        fig.suptitle(title,x=.04,ha="left",fontsize=18,fontweight="bold",y=.95)
        for ax in pair:
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dfebf0")
            ax.tick_params(length=0,pad=7)
        return fig,pair

    def bars(ax,labels,y,name,offset,color,width=.24,denom=None):
        x = np.arange(len(labels))
        artist = ax.bar(x+offset,y,width,label=name,color=color)
        if denom:
            ax.bar_label(artist,labels=[str(int(n)) if denom==12 else f"{int(n)}/{denom}" for n in y],padding=3,fontsize=10)
        ax.set_xticks(x,labels)

    def save(fig,name):
        fig.savefig(OUT/(name+".png"),dpi=155)
        plt.close(fig)

    fig,(a,b) = layout("어느 동작을 넘길 수 있을까?    |    시연 100개로 학습한 동결 모델")
    x = read("chunk_trials")
    order = ["bc","act","diffusion"]
    labels = ["BC","ACT","Diffusion"]
    for i,(case,label) in enumerate([("base","기본"),("hold","명령 유지"),("no_history","이력 제거")]):
        y = x[x.case==case].groupby("policy").min_mm.median().loc[order]
        bars(a,labels,y,label,.25*(i-1),[BLUE,TEAL,ORANGE][i])
    a.set_title("첫 3초의 큐브 최단 거리 중앙값 (mm)",loc="left")
    a.set_ylim(0,265)
    a.legend(frameon=False,ncol=3,loc="upper left")
    b.set_title("접촉 후 안착과 HOME까지 완료한 횟수",loc="left")
    prior = DATA.parent/"phase09-act-probe-v1"
    hand = pd.read_csv(prior/"handoff.csv")
    jaw = pd.read_csv(prior/"jaw.csv")
    for i,(df,name) in enumerate([(hand[hand.start=="lower"],"하강부터 6축"),
                                  (hand[hand.start=="close"],"폐쇄 6축"),(jaw,"폐쇄 1축")]):
        y = df.groupby("policy").complete.sum().loc[order]
        bars(b,labels,y,name,.26*(i-1),[BLUE,ORANGE,TEAL][i],denom=6)
    b.set_ylim(0,8)
    b.set_yticks([0,2,4,6])
    b.legend(frameon=False,ncol=3,fontsize=10,loc="upper left")
    fig.text(.04,.045,"기존 평가 배치 6개씩   ·   접촉 경보 시 중단   ·   집게 1축만 넘길 때 팔 5축과 나머지 작업은 FSM이 담당",color=INK)
    save(fig,"handoff")

    fig,(a,b) = layout("목표 조건부 행동 복제    |    명령 오차와 작업 완료를 따로 평가")
    err = read("prediction")
    a.set_title("하강·폐쇄 구간별 명령 RMSE 평균 (°)",loc="left")
    modes = ["history","goal","goal_phase"]
    for i,(split,label) in enumerate([("train","학습"),("validation","검증"),("development","개발")]):
        y = err[err.split==split].groupby("mode").rms_deg.mean().loc[modes]
        bars(a,["관절 이력","+ 목표 정보","+ 작업 단계"],y,label,.24*(i-1),[BLUE,TEAL,ORANGE][i])
    a.set_ylim(0,.27)
    a.legend(frameon=False,ncol=3,loc="upper left")
    b.set_title("새 배치에서 완료한 횟수 (각 조건 12건)",loc="left")
    rows = []
    for name,group,arms in [("jaw_test","폐쇄 1축",["fsm","bc","act"]),
                            ("goal_test","하강·폐쇄",["fsm","goal"])]:
        df = read(name)
        for k in arms:
            z = df[df["mode" if name=="goal_test" else "policy"]==k]
            assert len(z)==12
            row = dict(group=group,model=k,n=len(z),wall_median_s=float(z.wall_s.median()))
            for field in ("bilateral","lift","hold","transfer","placed","complete","strict",
                          "collision","drop","recontact","fallback","unexpected"):
                assert z[field].notna().all()
                row[field] = int(z[field].sum())
            rows.append(row)
    for i,(metric,label) in enumerate([("complete","안착·HOME"),("strict","선행 품질 포함")]):
        bars(b,["FSM ①","BC ①","ACT ①","FSM ②","목표 BC ②"],[r[metric] for r in rows],
             label,.38*(i-.5),[TEAL,BLUE][i],.36,12)
    b.set_ylim(0,16)
    b.set_yticks([0,3,6,9,12])
    b.legend(frameon=False,ncol=2,loc="upper left")
    fig.text(.04,.045,"① 집게 개폐축만 인계   ·   ② 정밀 하강과 폐쇄 6축 인계   ·   두 시험의 배치가 다르므로 같은 번호의 FSM과 비교",color=INK)
    save(fig,"goal_bc")
    (DATA/"summary.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    chart()
