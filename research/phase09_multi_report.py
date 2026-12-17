"""Summarize saved Kaggle metrics only. No training, private imagery or simulator."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-multi-v1"
FIG = ROOT/"figures/phase09"
METHODS = ("grid", "transfer", "rgb", "hsv", "depth")
NAMES = ["Grid", "Transfer", "RGB", "HSV", "Depth"]
COLORS = ["#57617d", "#8763ad", "#407fc1", "#139d97", "#144b55"]


def read(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (DATA/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(rows, *fields):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in fields), []).append(r)
    return out.items()


def total(rows, key):
    return sum(int(x[key]) for x in rows)


def percentile(rows, key, p=50):
    return round(float(np.percentile([float(x[key]) for x in rows], p)), 4) if rows else None


def summaries():
    records = []
    for source in ("selection", "color_selection"):
        rows = read(source)
        for keys in [("method","kind","name"), ("method","kind")]:
            for group, sample in groups(rows, *keys):
                ok = total(sample,"success")
                records.append(dict(method=group[0], kind=group[1], name=group[2] if len(group)>2 else "all",
                                    n=len(sample), allowed=total(sample,"allowed"), correct_target=ok,
                                    target_accuracy=ok/len(sample) if group[1] in ("normal","repeat") else None,
                                    wrong=total(sample,"wrong"), wrong_rate=total(sample,"wrong")/len(sample)))
    write("choices_by_class", records)
    records = []
    motions = read("reaches")+read("by_id")
    for keys in [("stage","request"), ("stage",)]:
        for group, sample in groups(motions,*keys):
            executed = [r for r in sample if int(r["command"])]
            n, k = len(sample), len(executed)
            success = total(sample,"success")
            records.append(dict(stage=group[0], name=group[1] if len(group)>1 else "all", n=n, executed=k,
                                held=n-k, success=success, rate=success/n, wrong=total(sample,"wrong"),
                                collision=total(sample,"collision"),
                                wrong_per_move=total(sample,"wrong")/k if k else None,
                                collision_per_move=total(sample,"collision")/k if k else None,
                                **{f"{key}_p{p}":percentile(executed if key.startswith("final") else sample,key,p)
                                   for key in ("final_xy_mm","final_dz_mm","sensor_ms","decision_ms","total_ms")
                                   for p in (50,95)}))
    write("reach_by_class", records)
    return records


def chart():
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "axes.spines.top":False,
                         "axes.spines.right":False, "font.size":10, "axes.titlepad":12,
                         "axes.titleweight":"bold", "text.color":"#172938", "axes.labelcolor":"#172938"})
    scores = read("grid_summary")+read("regions_summary")
    history = read("grid_learning")
    focus = read("focus")
    fig, axes = plt.subplots(2,2,figsize=(11,7.7),layout="constrained")
    for i, method in enumerate(METHODS[:2]):
        sample = [r for r in history if r["method"]==method]
        for k, style in (("train","-"), ("validation","--")):
            axes[0,0].plot(range(1,17),[float(r[k]) for r in sample],style,color=COLORS[i],
                           label=NAMES[i]+" "+k)
        axes[0,1].plot(range(1,17),[float(r["f1"]) for r in sample],color=COLORS[i],label=NAMES[i])
    for ax, title in zip(axes[0],["검출 손실", "Validation 클래스 평균 F1"]):
        ax.set(title=title,xlabel="Epoch",xticks=[1,4,8,12,16],ylim=(0,None))
        ax.legend(frameon=False,fontsize=9)
    values = [[],[],[],[]]
    for m in METHODS:
        s, = [r for r in scores if r["method"]==m and r["split"]=="test"]
        values[0].append(float(s["f1"]))
        for n, split in enumerate(["variant","partial","unknown"],1):
            rows = [r for r in focus if r["method"]==m and r["split"]==split]
            values[n].append(total(rows,"unknown_as_known" if n==3 else "correct_known")/len(rows))
    for ax, sets, title in [(axes[1,0],[(0,"기본 F1"),(1,"새 형상 재현율"),(2,"부분 가림 재현율")],
                             "기존 클래스    높을수록 좋음"),
                            (axes[1,1],[(3,"미지 물체 48개")],"미지 물체를 기존 클래스로 오인한 비율    낮을수록 좋음")]:
        for j,(i,label) in enumerate(sets):
            ax.bar(np.arange(5)+(j-(len(sets)-1)/2)*.25,values[i],width=.24 if len(sets)>1 else .54,
                   color=["#27597d","#2a9d8f","#d99336","#bf503e"][i],label=label)
        ax.set(xticks=np.arange(5),xticklabels=NAMES,ylim=(0,1.2),yticks=[0,.25,.5,.75,1],title=title)
        ax.legend(loc="upper left",ncol=3,frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.17)
    fig.savefig(FIG/"multi_detection.png",dpi=145)
    plt.close(fig)


def motion_chart(summary):
    solo = [r for r in summary if r["stage"]=="solo" and r["name"]!="all"]
    fig, (a,b) = plt.subplots(1,2,figsize=(11,6),layout="constrained",gridspec_kw={"width_ratios":[1.23,1]})
    y = np.arange(len(solo))
    left = np.zeros(len(solo))
    for key,label,color in [("success","정지 성공","#138677"),("failed","실행 후 실패","#cf644d"),("held","출발 보류","#cbd6df")]:
        x = [(s["executed"]-s["success"] if key=="failed" else s[key])/s["n"] for s in solo]
        a.barh(y,x,left=left,color=color,label=label)
        left += x
    for i,r in enumerate(solo):
        a.text(1.03,i,f'{r["success"]}/{r["n"]}',va="center",size=9)
    a.axvline(.9,color="#182936",ls="--",lw=1)
    a.set(yticks=y,yticklabels=[r["name"] for r in solo],xlim=(0,1.2),xticks=[0,.25,.5,.75,1],
          title="단독 접근 190회    점선은 90% 기준")
    a.invert_yaxis()
    a.legend(ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.46,-.05))
    for (stage,), rows in groups(read("idle"),"stage"):
        b.scatter([float(r["idle_mm"]) for r in rows],[float(r["reach_mm"]) for r in rows],
                  color="#087e85" if stage=="solo" else "#db7941",alpha=.7,s=26,
                  label="단독" if stage=="solo" else "복수")
    b.plot([.6,160],[.6,160],":",lw=1,color="#172938")
    b.axhline(2,color="grey",ls="--",lw=.9)
    b.axvline(2,color="grey",ls="--",lw=.9)
    b.set(xlabel="초기 자세 유지 중 최대 이동 (mm)",ylabel="팔 접근 중 최대 이동 (mm)",
          title="같은 배치의 물체 이동 155쌍    로그 축",xscale="log",yscale="log")
    b.set_aspect("equal")
    b.legend(frameon=False)
    fig.savefig(FIG/"multi_reach.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    summary = summaries()
    chart()
    motion_chart(summary)
