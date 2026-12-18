"""Korean figures from paired outcomes, including holds with zero issued commands."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from phase09_range_report import read, OUT, FIG, flag, failure, POLICIES

INK, MUTED, BLUE, TEAL, ORANGE, RED = "#162f43","#456075","#365baf","#007868","#b6551a","#a93b46"
LABELS = {"fsm":"고전 FSM","act":"ACT 폐쇄축","goal":"Goal BC","goal_history":"Goal BC + 평균 이력"}
STAGES = {"initial_scene":"최초 장면", "reobserve":"재관측·자세", "ik":"IK",
          "path":"경로 계획", "collision_check":"충돌 검사", "approach":"접근·하강",
          "close":"폐쇄","grip":"파지 판단","lift_transfer":"인양·운반","support_place":"지지·안착",
          "retreat_home":"후퇴·복귀","safety_budget":"한도·감시","other":"기타"}
GROUPS = ("oA","oB","oC","oD","pA","pB")


def canvas(title,n=2,height=5.8):
    fig,axes = plt.subplots(1,n,figsize=(13,height),squeeze=False)
    fig.subplots_adjust(top=.795,bottom=.20,left=.087,right=.97,wspace=.28)
    fig.suptitle(title,x=.044,ha="left",fontsize=18,fontweight="bold",y=.955)
    return fig,axes[0]


def save(fig,name,note):
    fig.text(.045,.04,note,color=MUTED,fontsize=10)
    fig.savefig(FIG/(name+".png"),dpi=150)
    plt.close(fig)


def heat(rows):
    fig,axes = canvas("9o   |   큐브와 통을 옮긴 위치별 안착·HOME 완료율",height=6.6)
    cm = LinearSegmentedColormap.from_list("range",["#f4c4a2","#fcf4d9","#66bba5","#007565"])
    cm.set_bad("#f1f4f7")
    for ax,(obj,groups,title) in zip(axes,[("cube",("oB","oD"),"큐브 위치    B + D"),
                                           ("dest",("oC","oD"),"통 위치    C + D")]):
        cell = [r for r in rows if r["group"] in groups]
        xy = np.array([[float(r[obj+"_x"]),float(r[obj+"_y"])] for r in cell])*1000
        ok = np.array([flag(r,"complete") for r in cell])
        x,y = np.arange(0,301,60),np.arange(-300,301,75)
        n = np.histogram2d(*xy.T,bins=(x,y))[0].T
        k = np.histogram2d(*xy.T,bins=(x,y),weights=ok)[0].T
        assert n.sum()==len(cell)==60
        val = np.divide(k,n,out=np.full_like(n,np.nan),where=n>0)
        grid = ax.pcolormesh(x,y,val,cmap=cm,vmin=0,vmax=1,edgecolors="white",linewidth=1.6)
        for j,i in zip(*np.nonzero(n)):
            ax.text(x[i]+30,y[j]+37.5,f"{k[j,i]:.0f}/{n[j,i]:.0f}",ha="center",va="center",
                    color="white" if val[j,i]>.8 else INK,fontweight="bold")
        ax.set_xticks(x)
        ax.set_yticks(y)
        ax.set(xlabel="베이스 X (mm)",ylabel="베이스 Y (mm)",title=title)
        bar = fig.colorbar(grid,ax=ax,pad=.04,shrink=.84,ticks=[0,.5,1])
        bar.ax.set_yticklabels(["0%","50%","100%"])
    save(fig,"workspace","칸 안은 완료 수 / 배치 수. 회색은 미관측이다. 양쪽을 이동한 D 30건은 좌우에 한 번씩 포함된다. 안전 정지도 분모에 남겼다.")


def polar():
    rows = read(OUT/"spatial.csv")
    fig,axes = canvas("9o   |   베이스에서 본 반경과 방위각에 따른 위치 일반화")
    for ax,facet in zip(axes,("r_mm","theta_rad")):
        for j,(obj,c,title) in enumerate((("cube",BLUE,"큐브 B + D"),("dest",TEAL,"통 C + D"))):
            sub = [r for r in rows if r["item"]==obj and r["facet"]==facet and "+" in r["group"]]
            for i,r in enumerate(sub):
                if not int(r["n"]):
                    continue
                x = i+(j-.5)*.28
                y,lo,hi = [100*float(r[k]) for k in ("rate","lo95","hi95")]
                ax.plot([x,x],[lo,hi],color=c,lw=2)
                ax.scatter(x,y,color=c,s=58,zorder=4,label=title if not i else None)
                ax.text(x,hi+5,f"{r['k']}/{r['n']}",ha="center",fontsize=9,color=c)
        ax.set_xticks(range(4),["1","2","3","4"] if facet=="r_mm" else
                      ["−1.28 ~ −0.64","−0.64 ~ 0","0 ~ 0.64","0.64 ~ 1.28"],fontsize=9)
        ax.set(title="반경 구간 (가까운 순)" if facet=="r_mm" else "방위각 구간 (rad)",
               ylabel="안착·HOME 완료율 (%)",ylim=(-5,118),xlim=(-.55,3.55))
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y",color="#dce5ec")
        ax.set_axisbelow(True)
    axes[0].legend(ncol=2,loc="upper left",bbox_to_anchor=(0,-.09),frameon=False)
    save(fig,"polar","점은 관측 비율, 선은 Wilson 95% 구간. 반경 경계는 큐브 172 / 198 / 224 / 250 / 276 mm, 통 177 / 194.75 / 212.5 / 230.25 / 248 mm다.")


def failures(rows):
    fig,(ax,) = canvas("실패 지점   |   마지막으로 관측한 중단 원인",1,7.3)
    fig.subplots_adjust(left=.23,bottom=.16,top=.83)
    groups = [(g,k) for g in GROUPS for k in (POLICIES if g[0]=="p" else ("fsm",))]
    cols = [name for name in STAGES if any(failure(r)==name and r["group"] in GROUPS for r in rows)]
    matrix = np.array([[sum(failure(r)==name for r in rows if r["group"]==g and r["policy"]==k)
                        for name in cols] for g,k in groups])
    ax.imshow(matrix,aspect="auto",cmap=LinearSegmentedColormap.from_list("counts",["#f4f6fa","#eebb91",RED]),
              vmin=0,vmax=max(1,matrix.max()))
    ax.set_xticks(range(len(cols)),[STAGES[c] for c in cols],fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(groups)),[g+"    "+LABELS[k] for g,k in groups])
    for i,v in enumerate(matrix):
        for j,n in enumerate(v):
            if n:
                ax.text(j,i,str(n),ha="center",va="center",color="white" if n>matrix.max()*.7 else INK)
    for i in (3.5,7.5):
        ax.axhline(i,color="white",lw=4)
    save(fig,"failures","행마다 30회. 빈칸은 0건이다. 안전 거부와 실제 접촉은 상세 CSV에서 구분한다. 3a·3b는 별도 회귀 진단이다.")


def comparison():
    rows = read(OUT/"rates.csv")
    fig,axes = canvas("9p   |   독립 배치에서 제어기별 완료와 선행 품질",height=5.55)
    fig.subplots_adjust(left=.16,right=.96,wspace=.48,bottom=.16)
    for ax,g,title in zip(axes,("pA","pB"),("A    기존 범위","B    넓은 범위")):
        for i,k in enumerate(POLICIES):
            for j,metric in enumerate(("complete","strict_complete")):
                r, = [r for r in rows if r["group"]==g and r["policy"]==k and
                      r["metric"]==metric and r["scope"]=="all"]
                x,lo,hi = [100*float(r[q]) for q in ("rate","lo95","hi95")]
                y = i+.33*j
                c = (BLUE,TEAL)[j]
                ax.plot([lo,hi],[y,y],color=c,lw=2)
                ax.scatter(x,y,s=57,color=c)
                ax.text(121,y,r["k"]+"/30",va="center",ha="right",color=c,fontsize=10)
        ax.set_yticks(np.arange(4)+.16,[LABELS[k] for k in POLICIES])
        ax.set_xticks([0,25,50,75,100])
        ax.set(xlim=(-4,124),ylim=(3.8,-.45),title=title)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce5ec")
    fig.text(.045,.054,"●  안착·HOME",color=BLUE,weight="bold")
    fig.text(.18,.054,"●  엄격 완료",color=TEAL,weight="bold")
    fig.text(.32,.054,"각 분포에서 30개 배치를 공유한다. 가로선은 완료율(%)의 Wilson 95% 구간이다.",color=MUTED)
    fig.savefig(FIG/"comparison.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    font = next(f.name for f in font_manager.fontManager.ttflist if f.name in
                ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic"))
    plt.rcParams.update({"font.family":font,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.unicode_minus":False,"font.size":11,"axes.titleweight":"bold",
                         "axes.titlepad":12,"text.color":INK,"axes.labelcolor":INK,
                         "ytick.color":MUTED,"xtick.color":MUTED,"axes.edgecolor":"#c9d6df"})
    trials = read(OUT/"trials.csv")
    heat(trials)
    polar()
    failures(trials)
    comparison()
