"""Korean figures and paired tables from published summary metrics, without simulation."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-stability-v1"
FIG = ROOT/"figures/phase09"
BASE, NEW, THIRD = "#984432", "#02786b", "#325a97"
LABELS = {"pen":"펜", "yellow_tube":"노란 튜브", "block":"큐브", "bottle":"병", "cup":"컵"}


def read(stem):
    with (DATA/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def pick(rows, **criteria):
    return [row for row in rows if all(row[k]==v for k,v in criteria.items())]


def pct(rows,key,p=50):
    return float(np.percentile([float(r[key]) for r in rows],p)) if rows else None


def totals(rows,key):
    return sum(int(r[key]) for r in rows)


def summarize():
    records = []
    data = read("stable_reach")
    for name in LABELS:
        for v in ("base","candidate"):
            rows = pick(data,name=name,version=v)
            if not rows:
                continue
            moved = pick(rows,command="1")
            ok = totals(rows,"success")
            records.append(dict(name=name,version=v,n=len(rows),command=len(moved),held=len(rows)-len(moved),
                                success=ok,rate=ok/len(rows),rate_if_started=ok/len(moved) if moved else None,
                                center_success=totals(rows,"center_success"),wrong=totals(rows,"wrong"),
                                collision=totals(rows,"collision"),objective=rows[0]["level"],
                                xy_p50_mm=pct(moved,"final_xy_mm"),dz_p50_mm=pct(moved,"objective_dz_mm"),
                                peak_shift_mm=max((float(x["shift_mm"]) for x in moved),default=None),
                                decision_p95_ms=pct(rows,"decision_ms",95),total_p95_ms=pct(rows,"total_ms",95)))
    with (DATA/"stable_summary.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    return records


def setup():
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.spines.top":False,
                         "axes.spines.right":False,"font.size":10,"axes.titlepad":12,
                         "axes.titleweight":"bold","text.color":"#172938","axes.labelcolor":"#172938"})


def physics():
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.2),layout="constrained")
    metrics = read("support")
    for a,name in zip(axes,("pen","yellow_tube")):
        order = ["original","firm","multi","multi_firm","multi_roll","multi_firm_roll"]
        for i,k in enumerate(order):
            vals = [float(x["peak_mm"]) for x in pick(metrics,name=name,split="validation",mode=k)]
            color = NEW if k=="multi_roll" else (THIRD if k=="multi_firm_roll" else BASE)
            a.scatter(vals,i+np.linspace(-.16,.16,len(vals)),color=color,alpha=.7,s=20)
        a.set(title=LABELS[name]+"    조건별 10회",xscale="log",xlim=(.4,160),
              xlabel="3초 동안 최대 중심 이동 (mm, 로그 축)",yticks=range(6),
              yticklabels=["기존","시간상수 단축","다중 접촉","다중 + 시간상수","다중 + 구름 마찰","세 요소 결합"])
        a.set_xticks([.5,1,2,5,10,25,50,100],["0.5","1","2","5","10","25","50","100"])
        a.axvline(2,color="#142f45",ls="--",lw=1.2)
        a.axvspan(.4,2,color=NEW,alpha=.05)
        a.grid(axis="x",which="major",alpha=.15)
        a.invert_yaxis()
    fig.suptitle("팔이 정지한 장면에서 접촉 조건 비교     |     점선 왼쪽이 2mm 이내",fontsize=13)
    fig.savefig(FIG/"stability_support.png",dpi=145)
    plt.close(fig)


def transfer(records):
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,4.2),layout="constrained")
    clearance = read("clearance")
    labels = ["기존","경유점만 상단 기준","두 점 모두 상단 기준"]
    for j,(method,col) in enumerate([("knn",THIRD),("ik",NEW)]):
        counts = [len(pick(clearance,method=method,level=level,status="clear"))
                  for level in ("center","via","top")]
        bars = a.barh(np.arange(3)+.32*(j-.5), counts, height=.3,color=col,
                      label=("k-NN","수치 IK")[j])
        a.bar_label(bars,padding=3)
    a.set(title="이전 경로 거부 37건 재검사",xlim=(0,37),yticks=range(3),yticklabels=labels,
          xlabel="빈 모델에서 검사 통과 (건)")
    a.invert_yaxis()
    for j,(v,col) in enumerate([("base",BASE),("candidate",NEW)]):
        counts = [pick(records,name=name,version=v)[0]["success"] for name in LABELS]
        bars = b.barh(np.arange(5)+.32*(j-.5),counts,height=.3,color=col,
                      label=("기존 중심 목표","새 조건")[j])
        b.bar_label(bars,padding=3)
    b.set(title="첫 통합 시험    물체별 20회",yticks=range(5),yticklabels=LABELS.values(),
          xlim=(0,22),xlabel="조건별 성공 (병과 컵의 새 목표는 상단 +50mm)")
    b.axvline(18,ls=":",lw=1,color="black")
    b.invert_yaxis()
    for ax in (a,b):
        ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.48,-.16))
        ax.grid(axis="x",alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(FIG/"stability_reach.png",dpi=145)
    plt.close(fig)


def paired():
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,4.1),layout="constrained")
    samples = pick(read("pitch"),split="test",command="1")
    for seed in sorted({r["seed"] for r in samples}):
        pair = sorted(pick(samples,seed=seed),key=lambda r:r["pitch"])
        a.plot([0,1],[float(r["objective_dz_mm"]) for r in pair],color="#929fa8",alpha=.55,lw=1)
    for x,pitch in enumerate(["0.16","0.44"]):
        y = [float(r["objective_dz_mm"]) for r in pick(samples,pitch=pitch)]
        a.scatter([x]*len(y),y,color=[BASE,NEW][x],s=18)
    a.axhline(15,color=BASE,ls="--",lw=1)
    a.set(title="병 상단 정지    양쪽 모두 출발한 18쌍",xticks=[0,1],xticklabels=["0.16 rad","0.44 rad"],
          xlim=(-.3,1.3),ylabel="마지막 수직 절대오차 (mm)",xlabel="마지막 자세의 기울기    점선은 15mm 기준")
    for mode,name,color in [("rgb_depth","기존 RGB와 깊이",BASE),("depth","깊이만",NEW)]:
        y = np.sort([float(r["observation_ms"]) for r in pick(read("observe_cost"),mode=mode)])
        b.plot(np.linspace(0,100,len(y)),y,label=name,color=color,lw=2)
    b.axhline(1000/30,color="black",ls="--",lw=1)
    b.set(title="관측 지연 분포    같은 장면 102쌍",ylabel="실제 장면 관측 (ms)",ylim=(0,None),
          xlabel="각 방법에서 빠른 순서 (%)    점선은 30Hz 예산")
    b.legend(frameon=False)
    for ax in (a,b):
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(FIG/"stability_pitch.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    setup()
    physics()
    transfer(summarize())
    paired()
