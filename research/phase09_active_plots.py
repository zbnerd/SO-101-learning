"""Plot recorded observations and one-step errors. No model execution."""
import numpy as np

from phase09_active_report import ACTIVE, SOURCE, ROOT, read, indexed
from phase09_range_plots import plt, font_manager, canvas, INK, BLUE, TEAL, ORANGE, MUTED

FIG = ROOT/"figures/phase09"


def save(fig, name, note):
    fig.text(.045,.048,note,color=MUTED,fontsize=10.5)
    fig.savefig(FIG/name,dpi=140)
    plt.close(fig)


def visibility():
    sets = indexed(read(ACTIVE/"views.csv"))
    fig,(ax,bx) = canvas("9q   |   HOME에서 통이 보이는 영역과 125 mm 가설")
    for reason,name,color in zip(("clear","occluded","uncertain"),("통과","가림 판정","후보 미확정"),
                                 (TEAL,ORANGE,BLUE)):
        rows = [s["home"] for s in sets["new"] if s["home"]["reason"]==reason]
        ax.scatter([float(r["dest_y"])*1000 for r in rows],[float(r["dest_x"])*1000 for r in rows],
                   s=36,c=color,label=f"{name}  {len(rows)}",zorder=3,edgecolors="white",linewidths=.5)
    ax.axvspan(-125,125,color="#f5e9dd",alpha=.55)
    ax.legend(ncol=3,fontsize=9,loc="lower center",frameon=False,columnspacing=.5)
    ax.set(title="신규 90개 배치",xlabel="통 중심 Y (mm)",ylabel="통 중심 X (mm)",ylim=(0,260))
    ax.annotate("3131015",(-123.23,191.62),(-222,231),arrowprops=dict(arrowstyle="->",color=INK))
    xs = [110,120,125,130,135,145]
    for shape,marker,name,color in [("round_bin","o","원형",BLUE),("square_bin","s","사각",TEAL)]:
        def count(y):
            return sum(int(s["home"]["correct_clear"]) for s in sets["edge"]
                       if s["home"]["shape"]==shape and round(abs(float(s["home"]["dest_y"]))*1000)==y)
        bx.plot(xs,[count(y) for y in xs],color=color,marker=marker,label=name,lw=2,ms=8)
    bx.axvline(125,color=MUTED,ls="--",zorder=0)
    bx.legend(loc="upper left",frameon=False,ncol=2)
    bx.set(title="경계 실험 48개 배치",xlabel="통 중심 |Y| (mm)",ylabel="형상별 관측 통과 건수 (각 4개)",
           xticks=xs,yticks=range(5),ylim=(-.25,4.8))
    for a in (ax,bx):
        a.grid(axis="y",alpha=.25)
    save(fig,"active/boundary.png","왼쪽 음영은 기존 90건에서 사후 발견한 구간이다. 오른쪽은 각 거리에서 X 두 값과 좌우 두 방향을 대조했다.")


def views():
    rows = [r for r in read(ACTIVE/"paired.csv") if r["split"]=="new"]
    names = ["HOME","팔 숨김","카메라 -170 mm","카메라 +170 mm","베이스 -1.4 rad","베이스 +1.4 rad","세 자세 합집합"]
    fig,(ax,bx) = canvas("9q   |   같은 90개 장면을 다른 위치에서 보면 무엇이 달라질까?",height=6)
    fig.subplots_adjust(left=.155,wspace=.14)
    y = np.arange(len(rows))
    ax.barh(y,[int(r["k"]) for r in rows],color=[BLUE,MUTED,TEAL,TEAL,TEAL,TEAL,MUTED],height=.58)
    ax.set(yticks=y,yticklabels=names,xlim=(0,103),title="정확한 빈 통 확인 건수")
    bx.barh(y,[int(r["gained"]) for r in rows],color=TEAL,height=.58)
    bx.barh(y,[-int(r["lost"]) for r in rows],color=ORANGE,height=.58)
    bx.axvline(0,color=MUTED,lw=1)
    bx.set(yticks=[],xlim=(-47,54),title="HOME 대비 잃은 건수와 새로 얻은 건수")
    for i,r in enumerate(rows):
        ax.text(int(r["k"])+1,i,r["k"],va="center")
        if int(r["gained"]):
            bx.text(int(r["gained"])+1,i,"+"+r["gained"],va="center",color=TEAL)
        if int(r["lost"]):
            bx.text(-int(r["lost"])-1,i,"-"+r["lost"],ha="right",va="center",color=ORANGE)
    for a in (ax,bx):
        a.invert_yaxis()
        a.grid(axis="x",alpha=.2)
    save(fig,"active/paired.png","회색은 진단 대조군이다. 세 자세 합집합은 HOME과 양쪽 베이스 자세에서 한 번이라도 확인된 배치 수다. 이동 명령은 0개다.")


def errors():
    rows = {r["key"]:r for r in read(SOURCE/"scores.csv")}
    fig, axes = canvas("9r   |   같은 합성 전문가 상태에서 다음 명령을 얼마나 잘 맞히나?",height=6.2)
    fig.subplots_adjust(left=.125,wspace=.28)
    for ax,metric,title in zip(axes, ("all_deg","closing_deg"), ("전체 시점 · 6축","폐쇄 명령 구간 · 집게축")):
        baseline = float(rows["hold"][metric])
        ax.axvline(baseline,color=MUTED,ls="--",lw=1.4,zorder=0)
        keys = ["bc","act","diffusion"]
        for i,k in enumerate(keys):
            x,y = (float(rows[d+"_"+k][metric]) for d in ("real","sim100"))
            ax.plot([x,y],[i,i],lw=2,color="#acbdc9")
            for val,c,dy in ((x,ORANGE,-.245),(y,TEAL,.25)):
                ax.plot(val,i,"o",color=c,ms=9)
                ax.text(val,i+dy,f"{val:.4f}",ha="center",va="center",color=c)
        ax.set_xscale("log")
        ax.set_xlim(min(float(r[metric]) for r in rows.values())/1.6,
                    max(float(r[metric]) for r in rows.values())*1.65)
        ax.set(yticks=np.arange(3),yticklabels=("BC","ACT","Diffusion"),ylim=(2.5,-.55),
               title=title,xlabel="명령 RMSE (도, 로그 눈금)")
        ax.grid(axis="x",alpha=.17)
    fig.text(.055,.05,"●  실물 가중치",color=ORANGE,weight="bold")
    fig.text(.2,.05,"●  합성 100개",color=TEAL,weight="bold")
    fig.text(.37,.05,"점선은 현재 자세 유지다. 검증 13개 시연의 다음 명령을 비교했다.",color=MUTED)
    fig.savefig(FIG/"source_audit/errors.png",dpi=140)
    plt.close(fig)


def withdrawal():
    rows = read(SOURCE/"withdrawal_summary.csv")
    fig,(a,b) = canvas("9r   |   후퇴할 때 전문가의 다음 관절 명령과 얼마나 달랐나?",height=6.3)
    fig.subplots_adjust(left=.115,wspace=.33)
    names = ["BC","ACT","Diffusion"]
    for i,r in enumerate(rows):
        real,x,y = (float(r[k]) for k in ("real_deg","sim50_deg","sim100_deg"))
        a.plot([y,real],[i,i],lw=2,color="#c7d5de")
        for value,color in ((y,TEAL),(real,ORANGE)):
            a.plot(value,i,"o",color=color,ms=9)
            a.text(value,i-.24,f"{value:.4f}",color=color,ha="center",va="center")
        b.plot([0,1],[x,y],"o-",color=(BLUE,TEAL,ORANGE)[i],ms=7,label=names[i])
        for step,z in enumerate((x,y)):
            b.text(step+(.065 if step else -.065),z,f"{z:.4f}",ha="left" if step else "right",
                   color=(BLUE,TEAL,ORANGE)[i],va="center")
    a.axvline(float(rows[0]["hold_deg"]),color=MUTED,ls="--")
    a.set_xscale("log")
    a.set(title="실물 전용과 합성 100개 전용",xlim=(.005,4),ylim=(2.45,-.5),
          yticks=range(3),yticklabels=names,xlabel="6축 RMSE (도, 로그 눈금)")
    b.set(title="합성 Train 시연 수에 따른 차이",xticks=[0,1],xticklabels=["50개","100개"],
          ylabel="6축 RMSE (도)",ylim=(0,.068),xlim=(-.37,1.4))
    b.legend(loc="upper center",ncol=3,fontsize=9,frameon=False)
    b.grid(axis="y",alpha=.2)
    fig.text(.04,.05,"●  실물 전용",color=ORANGE,weight="bold")
    fig.text(.16,.05,"●  합성 100개",color=TEAL,weight="bold")
    fig.text(.30,.05,"왼쪽 점선은 현재 자세 유지다. 과거 개발 장면 3개의 후퇴 구간 324시점을 재집계했다.",color=MUTED)
    fig.savefig(FIG/"source_audit/withdrawal.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    font = next(f.name for f in font_manager.fontManager.ttflist if f.name in
                ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic"))
    plt.rcParams.update({"font.family":font,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.unicode_minus":False,"font.size":11,"axes.titleweight":"bold",
                         "axes.titlepad":12,"text.color":INK,"axes.labelcolor":INK,
                         "ytick.color":MUTED,"xtick.color":MUTED,"axes.edgecolor":"#c9d6df"})
    visibility()
    views()
    withdrawal()
    if (SOURCE/"scores.csv").is_file():
        errors()
