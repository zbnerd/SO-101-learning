"""Summarize retrieved CPU metrics. No physics execution, inference or data fitting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from phase09_fsm_core import FLOW,RETRIES
from phase09_lift_report import interval

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-fsm-v1"
FIG=ROOT/"figures/phase09/fsm"
INK,TEAL,BLUE,RED,GOLD="#173552","#00776C","#315CAE","#BE403A","#AE651A"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def write(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")


def summarise():
    ref=read("reference").set_index("seed").sort_index()
    reg=read("regression").set_index("seed").sort_index()
    keys="commands actions poses velocities physical strict vetted".split()
    eq=ref[keys].eq(reg[keys])
    write("comparison",eq.astype(int).reset_index())
    assert eq.all().all() and len(eq)==30
    d=read("test")
    f=read("fault")
    output=[]
    def rate(split,name,a,n):
        lo,hi=interval(a,n)
        output.append(dict(split=split,metric=name,k=a,n=n,rate=a/n if n else None,lo=lo,hi=hi))
    for kind,x in (("test",d),("round",d[d["shape"]=="round_bin"]),("square",d[d["shape"]=="square_bin"])):
        for key in ("physical","strict","home","verified","unexpected","collision","drop","transfer"):
            rate(kind,key,int(x[key].sum()),len(x))
        done=(x.end=="COMPLETE")&x.physical.eq(1)
        rate(kind,"first",int((done & x.retries.eq(0)).sum()),len(x))
        rate(kind,"final",int(done.sum()),len(x))
        rate(kind,"strict_home",int((done & x.strict.eq(1)).sum()),len(x))
        rate(kind,"home_given_verified",int(x.home.sum()),int(x.verified.sum()))
    for name,x in f.groupby("policy"):
        for k in ("pass_case","unsafe","triggered"):
            rate(name,k,int(x[k].sum()),len(x))
    write("rates",output)
    rows=[]
    for group in ("test","fault"):
        log=read(group+"_events")
        for state in FLOW[:-1]+["RECOVERY"]:
            x=log[log.previous==state]
            ok=~x.state.isin(["SAFE_STOP","RECOVERY"])
            rows.append(dict(split=group,state=state,n=len(x),passed=int(ok.sum()),
               stop=int((x.state=="SAFE_STOP").sum()),retry=int((x.state=="RECOVERY").sum()),
               median_s=x.wall_s.median(),p95_s=x.wall_s.quantile(.95)))
    write("states",rows)
    attempts=[]
    for split in ("pilot","fault","test","validation"):
        for task,events in read(split+"_events").groupby("task"):
            events=events.sort_values("index").reset_index(drop=True)
            for i in events.index[events.state=="RECOVERY"]:
                # The second hop records the time spent in the re-entered state.
                a,b=events.iloc[i],events.iloc[i+2]
                assert b.previous==a.previous
                attempts.append(dict(split=split,task=task,state=a.previous,reason=a.event,
                    destination=b.state,local_ok=int(b.state not in ("RECOVERY","SAFE_STOP")),
                    sim_s=b.sim_s-a.sim_s,wall_s=events.iloc[i+1].wall_s+b.wall_s))
    write("recovery",attempts)
    stats=[]
    for key in ("elapsed duration retries v_peak a_peak home_error rest_speed home_time guard_ms "
                "camera_ms cloud_ms ik_ms curve_ms screen_ms servo_convex_ms bounds_ms shell_ms monitor_s").split():
        series=d[key].dropna()
        stats.append(dict(metric=key,n=len(series),mean=series.mean(),median=series.median(),
                          std=series.std(),p95=series.quantile(.95),maximum=series.max()))
    write("cost",stats)


def save(fig,name,title,note):
    fig.suptitle(title,x=.04,y=.975,ha="left",fontsize=17,fontweight="bold",color=INK)
    fig.text(.04,.022,note,ha="left",fontsize=10,color="#465D72")
    fig.tight_layout(rect=(.016,.065,.99,.935),h_pad=2,w_pad=2)
    fig.savefig(FIG/(name+".png"),dpi=145)
    plt.close(fig)


def diagram():
    fig,ax=plt.subplots(figsize=(14.8,8))
    ax.set(xlim=(-.56,4.56),ylim=(-1.15,4.43))
    ax.axis("off")
    def xy(i):
        r,k=divmod(i,5)
        return (4-k if r%2 else k),4-r
    for i,s in enumerate(FLOW):
        x,y=xy(i)
        outline=GOLD if s in RETRIES else TEAL if s=="COMPLETE" else BLUE
        if i:
            a,b=xy(i-1)
            dx,dy=x-a,y-b
            ax.annotate("",(x-.414*dx,y-.27*dy),(a+.414*dx,b+.27*dy),
                        arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.5))
        ax.add_patch(plt.Rectangle((x-.41,y-.26),.82,.52,fc="#F5F8FB",ec=outline,lw=1.5))
        ax.text(x,y+.107,f"{i+1:02d}",ha="center",va="center",color=outline,weight="bold")
        ax.text(x,y-.086,s,ha="center",va="center",fontsize=9,weight="bold")
    for x,title,text,color in ((.72,"RECOVERY","주황색 상태에서 한 번만 같은 단계로 복귀",GOLD),
                              (3.24,"SAFE_STOP","위험·취소·예산 소진 시 모든 단계에서 명령 차단",RED)):
        ax.text(x,-.62,title,color=color,weight="bold",fontsize=13,ha="center")
        ax.text(x,-.89,text,ha="center",fontsize=11)
    save(fig,"states","01    단일 작업의 실행 순서와 중단 조건",
         "파란색과 주황색 칸은 정상 실행 순서다. 안착까지만 비교하는 회귀 시험은 22번에서 COMPLETE로 이동한다.")


def timeline():
    fig,axes=plt.subplots(2,1,figsize=(13,7.8),gridspec_kw={"height_ratios":[1,1.2]})
    normal=read("test_events")
    fault=read("fault_events")
    groups=[("접근",["APPROACH","DESCEND"]),("파지",["GRASP"]),("인양",["LIFT","VERIFY_HOLD"]),
            ("운반",["TRANSPORT"]),("배치",["PLACE","RELEASE"]),("후퇴",["RETRACT"]),
            ("확인",["VERIFY_PLACEMENT"]),("복귀",["RETURN_HOME"])]
    colors=[BLUE,"#8450A6",TEAL,"#487B95",GOLD,"#A24D73","#5B7D3C",INK]
    keys=["none","noise","loss","drift","unilateral"]
    for i,key in enumerate(keys):
        df=normal if i==0 else fault
        df=df[df.task.str.endswith("-"+key)]
        d=df[df.task==df.task.min()].sort_values("index")
        for k,(label,moves) in enumerate(groups):
            for j in d[d.previous.isin(moves)].index:
                u=d.loc[j]
                start=d.loc[d["index"]==u["index"]-1,"sim_s"].iloc[0]
                axes[0].barh(-i,u.sim_s-start,left=start,height=.65,color=colors[k])
            axes[0].plot([],[],lw=7,color=colors[k],label=label if i==0 else None)
        rec=d[d.state=="RECOVERY"]
        axes[0].scatter(rec.sim_s,[-i]*len(rec),marker="D",color="white",edgecolors=INK,s=42,zorder=3)
        last=d.iloc[-1]
        axes[0].text(last.sim_s+.35,-i,last.state,va="center",color=TEAL if last.state=="COMPLETE" else RED)
    ax=axes[0]
    ax.legend(ncol=8,loc="lower left",bbox_to_anchor=(0,1.0),frameon=False,fontsize=9)
    ax.set(yticks=-np.arange(5),yticklabels=keys,xlabel="MuJoCo 시각 (s)",xlim=(0,35))
    ax=axes[1]
    costs=read("states").query("split=='test' and n>0").nlargest(9,"median_s").iloc[::-1]
    ax.barh(costs.state,costs.p95_s,color="#CADAE4",label="p95")
    ax.barh(costs.state,costs.median_s,color=TEAL,label="중앙값")
    ax.set_xlabel("상태 체류 시간 (벽시계 s)")
    ax.legend(frameon=False)
    save(fig,"timeline","02    정상 작업과 오류 주입 후의 진행",
         "위는 각 조건 첫 배치다. 마름모는 복구 진입, 오류 시험은 안착까지만 실행했다. 아래는 독립 정상 시험에서 체류 시간이 긴 상태다.")

def home():
    d=read("test_home")
    p=read("test_plans")
    fig=plt.figure(figsize=(13,8))
    ax=fig.add_subplot(121,projection="3d")
    for i,(_,path) in enumerate(d.groupby("seed")):
        ax.plot(path.x*1000,path.y*1000,path.z*1000,color=TEAL if i else INK,
                alpha=.3 if i else 1,lw=1.2 if i else 2)
    ax.scatter(1000*d.x.iloc[0],1000*d.y.iloc[0],1000*d.z.iloc[0],color=GOLD,s=50,label="후퇴 완료")
    ax.scatter(1000*d.x.iloc[-1],1000*d.y.iloc[-1],1000*d.z.iloc[-1],color=RED,s=50,label="HOME")
    ax.view_init(elev=26,azim=-45)
    ax.set(xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)",title="실제 TCP 경로 · 로봇 베이스 좌표")
    ax.legend(frameon=False,loc="lower left")
    ax=fig.add_subplot(222)
    for _,path in d.groupby("seed"):
        ax.plot(path.step/30,path.error,color=BLUE,alpha=.45)
    ax.axhline(.01,c=RED,ls="--",label="0.01 rad")
    ax.set(yscale="log",xlabel="복귀 시작 후 시간 (s)",ylabel="최대 관절 오차 (rad)",title="HOME 관절 오차")
    ax.legend(frameon=False)
    ax=fig.add_subplot(224)
    for name,color in (("waypoint",TEAL),("rrt",BLUE)):
        g=p[p.method==name]
        passed=g.status.eq("clear")
        ax.scatter(g.ms,g.clearance_mm,c=color,label=f"{name}   {passed.sum()}/{len(g)}",s=26,alpha=.7)
    ax.legend(frameon=False)
    ax.set(xlabel="계획과 검사 (ms)",ylabel="여유 (mm)",title="예측 경로의 최소 잔여 간격")
    save(fig,"home","03    개방 상태의 복귀 궤적과 두 경로 후보",
         "같은 장면에서 두 후보를 검사했다. 여유는 통과 안착 물체를 덮는 보수적 경계에 안전 여백까지 뺀 값이다.")


def outcomes():
    d=read("test")
    rates=read("rates").query("split=='test'").set_index("metric")
    f=read("fault")
    fig,axs=plt.subplots(2,2,figsize=(14,8.7))
    ax=axs[0,0]
    keys=["first","final","physical","strict_home"]
    r=rates.loc[keys]
    ax.barh(range(4),r.rate*100,color=[BLUE,TEAL,TEAL,INK],height=.6)
    for i,(_,x) in enumerate(r.iterrows()):
        ax.text(1,i,f"{int(x.k)}/{int(x.n)}",color="white",va="center",weight="bold")
    ax.set(yticks=range(4),yticklabels=["첫 시도 + 복귀","복구 포함 + 복귀","물리 안착","엄격 + 복귀"],
           title="신규 정상 배치 (%)",xlim=(0,102))
    ax.invert_yaxis()
    ax=axs[0,1]
    for x,k in enumerate(("test","fault")):
        a=d if k=="test" else f
        count=a.retries.value_counts()
        ax.bar(count.index-.18+.36*x,count,width=.35,color=[BLUE,TEAL][x],label=k)
    ax.legend(frameon=False)
    ax.set(title="작업당 명시적 재시도",ylabel="건수",xticks=range(int(max(d.retries.max(),f.retries.max()))+1))
    groups=[("관측",FLOW[1:4]),("접근",FLOW[4:8]),("파지",FLOW[8:11]),("인양",FLOW[11:13]),
            ("운반",FLOW[13:16]),("배치",FLOW[16:20]),("후퇴",FLOW[20:21]),("안착",FLOW[21:22])]
    ax=axs[1,0]
    done=read("states")
    for split,color in [("test",BLUE),("fault",GOLD)]:
        ratios=[]
        for _,states in groups:
            g=done[(done.split==split)&done.state.isin(states)]
            ratios.append(g.passed.sum()*100/max(1,g.n.sum()))
        ax.plot(range(len(groups)),ratios,"o-",color=color,label=split)
    ax.set(xticks=np.arange(len(groups)),xticklabels=[x[0] for x in groups],
           ylabel="정상 전이 (%)",ylim=(0,108),title="상태군별 전이 · 복구 진입은 별도")
    ax.legend(frameon=False)
    ax=axs[1,1]
    out=f.outcome.value_counts()
    ax.barh(out.index,out.values,color=[TEAL if x=="recovered" else GOLD for x in out.index])
    for i,v in enumerate(out.values):
        ax.text(v+.25,i,str(v),va="center")
    ax.set(xlim=(0,max(out.values)*1.15),title="단일 오류 주입 후 결과",xlabel="건수")
    save(fig,"outcomes","04    정상 작업과 오류 주입 시험을 분리한 결과",
         "오류 시험은 20가지 조건을 두 배치에서 관찰했다. 동일 배치의 다른 조건을 독립 에피소드로 해석하지 않는다.")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    names={font.name for font in font_manager.fontManager.ttflist}
    font=next(n for n in ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic","Noto Sans CJK SC","Malgun Gothic","DejaVu Sans") if n in names)
    plt.rcParams.update({"font.family":font,"font.size":10,"axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
        "axes.labelcolor":INK,"axes.edgecolor":"#B1C4CF","axes.titleweight":"bold"})
    summarise()
    diagram()
    timeline()
    home()
    outcomes()
