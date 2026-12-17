"""Summarize stored Kaggle metrics. No robot, sensor, or policy execution."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from phase09_stability_report import setup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-servo-v1"
FIG = ROOT/"figures/phase09"
C = dict(A="#a63a25", B="#007566", C="#325a97", D="#854b9e")
LABELS = dict(A="고정", B="정지 후 재계획", C="주기 보정", D="비동기 인식")
CASE = dict(static="정적",bias5="5mm 오차",bias10="10mm 오차",shift="12mm 이동",noise="깊이 잡음",
            partial="부분 가림",hidden="완전 가림",pair="두 큐브",**{"return":"소실 후 복귀"})


def read(name):
    with (DATA/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def write(name,rows):
    with (DATA/(name+".csv")).open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def arr(group,field):
    return np.array([float(r[field]) for r in group if r.get(field)],dtype=float)


def pct(group,field,p=50):
    x = arr(group,field)
    return np.percentile(x,p) if x.size else None


def total(group,field):
    return int(arr(group,field).sum())


def aggregate(runs,events):
    moved = [r for r in runs if int(r["started"])]
    full = [r for r in moved if int(r["delivered"])==90]
    accepted = total(events,"accepted")
    retained = total(events,"retained")
    n = len(runs)
    row = dict(n=n,started=len(moved),full=len(full),success=total(runs,"success"),
               rate=total(runs,"success")/n,conditional=total(runs,"success")/len(moved) if moved else None,
               tight=total(runs,"tight"),wrong=total(runs,"wrong"),contacts=total(runs,"collision"),
               holds=total(runs,"stops"),observations=len(events),accepted=accepted,correct=retained,
               reacquired=retained/len(events) if events else None,id_accuracy=retained/accepted if accepted else None,
               corrected=total(runs,"corrections"),skipped=total(runs,"skipped"),overruns=total(runs,"overrun"),
               missed_slots=total(runs,"missed_slots"),delivered=total(runs,"delivered"),
               settled_n=len(arr(full,"settle_s")))
    for field in ("final_xy_mm","final_z_mm","final_xyz_mm"):
        x = arr(full,field)
        if x.size:
            for k,v in zip(("mean","median","p95","max"),[np.mean(x),*np.percentile(x,[50,95,100])]):
                row[field+"_"+k] = v
    for field in ("pre_mm","post_mm","path_mm","settle_s","sim_s","wall_s","task_ms"):
        row[field+"_median"] = pct(full,field)
    for field in ("inference_ms","receive_ms","apply_ms","apply_sim_ms"):
        for p in [50,95]:
            row[field+"_p"+str(p)] = pct(events,field,p)
    # Effective output rate within a burst. Exclude intervals between different episodes.
    stream = defaultdict(list)
    for e in events:
        stream[(e["case"],e["seed"])].append(e)
    intervals = []
    for group in stream.values():
        arrival = arr(group,"capture_wall_ms")+arr(group,"receive_ms")
        intervals.extend(np.diff(arrival))
    row["burst_hz"] = 1000/np.mean(intervals) if intervals else None
    return row


def summarize():
    info = json.loads((DATA/"servo.json").read_text())
    rows = []
    for prefix in ("servo_val","servo"):
        runs = read(prefix)
        events = read(prefix+"_events")
        for mode in C:
            for rate in sorted({r["hz"] for r in runs if r["mode"]==mode}):
                for case in ["all",*CASE]:
                    def subset(rows):
                        return [r for r in rows if r["mode"]==mode and r["hz"]==rate
                                and (case=="all" or r["case"]==case)]
                    g = subset(runs)
                    if g:
                        rows.append(dict(split="test" if prefix=="servo" else "validation",mode=mode,
                                         hz=rate,case=case,**aggregate(g,subset(events))))
    assert len(runs)==info["attempts"] and len(events)==info["snapshots"]
    write("servo_summary",rows)
    pairs = []
    for case in CASE:
        for mode in "BCD":
            group = [r for r in runs if r["case"]==case and r["delivered"]=="90"]
            old = {r["seed"]:r for r in group if r["mode"]=="A"}
            matched = [r for r in group if r["mode"]==mode and r["seed"] in old]
            if not matched:
                continue
            before = arr([old[r["seed"]] for r in matched],"final_xyz_mm")
            after = arr(matched,"final_xyz_mm")
            a,b = np.median(before),np.median(after)
            pairs.append(dict(case=case,mode=mode,n=len(before),a_median_mm=a,median_mm=b,
                              delta_medians_mm=b-a,improvement_pct=100*(1-b/a) if a else None,
                              paired_delta_mm=np.median(after-before),better=int(np.sum(after<before))))
    write("servo_pairs",pairs)
    return rows


def visibility():
    ref = read("reobserve")
    obs = read("track")
    fig,axes = plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
    for key,label,c in [("home","HOME 기준",C["A"]),("pose","촬영 자세 기준",C["B"])]:
        series = [r for r in ref if r["reference"]==key]
        x = sorted(set(int(r["frame"]) for r in series))
        y = [100*total([r for r in series if int(r["frame"])==n],"correct")/12 for n in x]
        axes[0].plot(np.array(x)/30,y,"o-",ms=4,color=c,label=label)
    axes[0].set(title="같은 상단 영상에서 배경만 교체  ·  12개 배치",xlabel="시뮬레이션 시각 (초)")
    sample = [r for r in obs if 6<=int(r["frame"])<=30]
    frames = sorted({int(r["frame"]) for r in sample})
    bottom = np.zeros(len(frames))
    for keys,label,c in [({"top"},"상단 분류 확인",C["C"]),({"front"},"정면 보완",C["B"])]:
        y = np.array([100*np.mean([r["reason"] in keys and r["correct"]=="1" for r in sample
                                  if int(r["frame"])==n]) for n in frames])
        axes[1].bar(frames,y,bottom=bottom,width=2.25,label=label,color=c)
        bottom += y
    axes[1].axvline(25.5,color=C["A"],linestyle="--",lw=1.2)
    axes[1].set(title="다중 시점 검증  ·  출발한 27개 배치",xlabel="명령 번호 (점선 왼쪽까지 보정 후보)",xticks=frames)
    for a in axes:
        a.set(ylim=(-3,105),ylabel="올바른 확인 (%)")
        a.grid(axis="y",alpha=.17)
        a.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    fig.savefig(FIG/"pbvs_visibility.png",dpi=155)
    plt.close(fig)


def reduce_example():
    # Keep the full control traces on Kaggle. A published metric excerpt reproduces the figure.
    path = DATA/"servo_example.csv"
    if path.exists():
        info = json.loads((DATA/"servo.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info["files"][path.name]
        rows = [{k:v for k,v in r.items() if k in ("case","seed","mode","frame","t_s","held","command_ms","loop_ms")
                 or k.startswith(("tcp_","est_","goal_"))} for r in read("servo_example") if r["case"]=="shift"]
        write("servo_path",rows)


def trajectory(case="shift"):
    rows = [r for r in read("servo_path") if r["case"]==case]
    if not rows:
        return
    fig,axes = plt.subplots(2,2,figsize=(12,7.3),layout="constrained")
    ax,ay,bx,by = axes.ravel()
    for m in C:
        g = [r for r in rows if r["mode"]==m]
        if not g:
            continue
        t = arr(g,"t_s")
        color = C[m]
        path = np.column_stack([arr(g,"tcp_"+a) for a in "xyz"])*1000
        truth = np.column_stack([arr(g,"goal_"+a) for a in "xyz"])*1000
        distance = np.linalg.norm(path-truth,axis=1)
        opts = dict(color=color,lw=1.85,alpha=.94,ls={"A":"-","B":"--","C":"-.","D":":"}[m])
        ax.plot(path[:,0],path[:,1],label=m+" "+LABELS[m],**opts)
        ax.scatter(*path[-1,:2],s=30,c=color)
        ay.plot(t-1/30,arr(g,"est_x")*1000,drawstyle="steps-post",**opts)
        bx.plot(t,distance,**opts)
        by.plot(t,distance,**opts)
    ax.scatter(*truth[-1,:2],marker="+",c="black",s=110,lw=1.8,zorder=8)
    ax.set(title="실제 패드 중점의 수평 궤적  ·  + 최종 목표",xlabel="로봇 X (mm)",ylabel="로봇 Y (mm)")
    ax.legend(loc="best",frameon=False,fontsize=9)
    ay.plot(t,truth[:,0],color="#222222",lw=1,ls="--",label="채점 기준",drawstyle="steps-post")
    ay.legend(loc="lower right",frameon=False,fontsize=9)
    ay.set(title="인식기가 추정한 큐브 중심 X",xlabel="시뮬레이션 시각 (초)",ylabel="로봇 X (mm)",xlim=(0,1.3))
    bx.set(title="TCP와 상단 정지 목표 간 거리",ylabel="3차원 오차 (mm)",xlabel="시뮬레이션 시각 (초)")
    by.set(title="정지 직전과 마지막 15개 명령  ·  0~25mm 확대",xlim=(2,3.02),ylim=(-.15,25),
           ylabel="3차원 오차 (mm)",xlabel="시뮬레이션 시각 (초)")
    by.axhline(5,ls="--",color="#283949",lw=1)
    by.axvspan(2.5,3,color=C["B"],alpha=.07)
    for a in axes.ravel():
        a.grid(alpha=.18)
    fig.suptitle(f'{CASE[case]}   |   시드 {rows[0]["seed"]}   ·   30Hz MuJoCo',fontsize=14)
    fig.savefig(FIG/("pbvs_"+case+".png"),dpi=150)
    plt.close(fig)


def comparison(summary):
    rows = [r for r in summary if r["split"]=="test"]
    cases = [key for key in CASE if any(r["case"]==key for r in rows)]
    fig,axes = plt.subplots(1,2,figsize=(10.4,5.6),layout="constrained")
    for ax,field,title in zip(axes,["success","tight"],["기존 정지 조건","정지 조건과 XYZ 5mm 동시 충족"]):
        group = [[next(r for r in rows if r["case"]==key and r["mode"]==m) for m in C] for key in cases]
        matrix = np.array([[r[field]/r["n"] for r in line] for line in group])
        ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(4),xticklabels=["A 고정","B 정지","C 주기","D 비동기"],
               yticks=range(len(cases)),yticklabels=[CASE[k] for k in cases],title=title)
        for i,line in enumerate(group):
            for j,r in enumerate(line):
                ax.text(j,i,f'{r[field]}/{r["n"]}',ha="center",va="center",
                        color="white" if matrix[i,j]>.55 else "#142f45")
    fig.suptitle("전체 시도 기준  ·  보류와 안전 정지 포함",fontsize=14)
    fig.savefig(FIG/"pbvs_outcomes.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    setup()
    visibility()
    comparison(summarize())
    reduce_example()
    trajectory()
