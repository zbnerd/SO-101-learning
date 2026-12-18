"""Offline analysis of archived Kaggle tables. Never runs a simulator or trains a model."""
import argparse
from pathlib import Path
from shutil import copyfile
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd
from phase09_lift_report import interval, decorate, COLORS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-path-v1"
FIG=ROOT/"figures/phase09/path"


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def save(frame,name):
    frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")


def finish(fig,name,title,note):
    fig.suptitle(title,x=.08,y=.98,ha="left",fontsize=17,weight="bold",color="#15354b")
    fig.text(.08,.887,note,fontsize=10,color="#485c69")
    fig.subplots_adjust(left=.085,right=.96,top=.79,bottom=.14,wspace=.29,hspace=.52)
    fig.savefig(FIG/(name+".png"),dpi=136)
    plt.close(fig)


def rates():
    rows=[]
    def add(split,method,key,col):
        n=len(col)
        k=int(col.sum())
        low,high=interval(k,n)
        rows.append(dict(split=split,method=method,metric=key,k=k,n=n,
                         rate=k/n if n else np.nan,low95=low,high95=high))
    for split in ("regression","ramp_validation","static_test"):
        for key,d in read(split).groupby("mode"):
            for metric in ("permit","lift","hold","pipeline"):
                add(split,key,metric,d[metric])
            add(split,key,"hold_given_permit",d[d.permit==1].hold)
    return rows,add


def collect_ramps(src,prior):
    for n in (1,2,3,4):
        for file in (src/f"out{n}").glob("*"):
            if file.suffix in (".json",".csv") and "_steps" not in file.name:
                copyfile(file,OUT/file.name)
    step=pd.read_csv(src/"out3/static_test_steps.csv")
    save(step[(step.seed==2521002)&(step.step<240)],"onset")
    frame=pd.read_csv(prior/"stress_trace.csv")
    sub=frame[(frame.stage=="lift") & frame.condition.isin(["slick","base"]) &
              (frame.frame<=14)].copy()
    sub["tangent_ratio"]=(sub.left_t+sub.right_t)/(sub.left_n+sub.right_n)
    save(sub[["seed","condition","frame","t","gap_mm","left_n","right_n","slip_mm",
              "alarm","tangent_ratio"]],"slip_warning")


def ramp_graphs():
    fig,axes=plt.subplots(1,3,figsize=(13,5))
    for (mode,g),c in zip(read("onset").groupby("mode"),COLORS):
        for ax,col,title,y in zip(axes,("elbow_ctrl","az","height_mm"),
                ("팔꿈치 명령","큐브 수직 가속도","큐브 상승량"),("rad","m/s²","mm")):
            decorate(ax,title,y)
            ax.plot(g.time,g[col],color=c,label=mode)
            ax.set_xlabel("시간 (s)")
    axes[0].legend(frameon=False)
    finish(fig,"ramp","첫 400 ms의 명령과 큐브 응답","신규 Test 2521002  ·  A 계단 유지, E 물리 스텝별 선형 보간  ·  동일 폐쇄 상태에서 분기")
    fig,axes=plt.subplots(1,3,figsize=(13,5))
    for (mode,g),c in zip(read("slip_warning").groupby("condition"),COLORS):
        for ax,col,title,y in zip(axes,("slip_mm","left_n","tangent_ratio"),
                ("손목 기준 미끄러짐","왼 패드 법선력","양쪽 접선력 합 / 법선력 합"),("mm","N","비율")):
            decorate(ax,title,y)
            for i,(_,a) in enumerate(g.groupby("seed")):
                ax.plot(a.t,a[col],color=c,label=mode if not i else None)
            ax.set_xlabel("시간 (s)")
    axes[0].axhline(2,color="#475666",ls="--")
    axes[0].legend(frameon=False)
    finish(fig,"slip","한쪽 접촉 경보 전에 2 mm를 넘긴 저마찰 조건","기존 9j 기본과 저마찰 각 4배치  ·  미끄러짐과 접선력은 채점용 기록  ·  마지막 저마찰 표본에서 경보 발생")


def collect_paths(src,v,test=False):
    path=src/f"out{v}"
    prefix="" if test else "val_"
    for f in path.iterdir():
        if f.suffix not in (".json",".csv") or f.name=="path_trace.csv":
            continue
        copyfile(f,OUT/(prefix+f.name))
    trace=pd.read_csv(path/"path_trace.csv",low_memory=False)
    # Selected curves. Full-resolution data and camera render stay with the private notebook.
    if test:
        save(trace[(trace.seed==trace.seed.min()) & trace.case.isin(["clear","high","over","blocked"])],
             "curves")
    else:
        save(trace[(trace.seed==trace.seed.min())&trace.case.isin(["clear","blocked"])],"val_curves")


def setup():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True,parents=True)
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((n for n in ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic") if n in names),
              "DejaVu Sans")
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"axes.spines.top":False,
                         "axes.spines.right":False,"font.size":10,"axes.labelsize":9})


def bin_graphs():
    d=read("grid")
    fig,axes=plt.subplots(1,4,figsize=(13,4.4))
    for ax,((kind,case),g) in zip(axes,d.groupby(["kind","case"])):
        grid=g[[str(i) for i in range(-23,24)]].to_numpy()
        ax.imshow(grid,cmap="viridis",origin="lower",extent=[-117.5,117.5,-117.5,117.5],vmin=0,vmax=51)
        ax.add_patch(plt.Circle((0,0),32.63,fill=False,edgecolor="#fffcfa",lw=1.3))
        ax.set_title(("원형" if kind=="round_bin" else "사각")+"  ·  "+("빈 통" if case=="empty" else "중앙 점유"))
        ax.set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    finish(fig,"occupancy","카메라로 측정한 통 내부 높이","통 중심 기준 5 mm 격자의 최대 높이  ·  어두운 바닥, 초록색 물체, 노란 테두리  ·  흰 원은 중앙 확인 범위")
    d=read("sessions")
    w=read("val_workspace")
    fig=plt.figure(figsize=(12,5.8))
    ax=fig.add_subplot(121,projection="3d")
    ax.scatter(w.x,w.y,w.z,s=2,color="#6595a0",alpha=.5)
    for x,y,z,c in [(d.first_x,d.first_y,.016,COLORS[1]),(d.x,d.y,.024,COLORS[2])]:
        ax.scatter(x,y,z,color=c,s=10)
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="개구각 0.29 rad · FK 표본")
    ax=fig.add_subplot(122)
    for n,g in d.groupby("shape"):
        ax.scatter(1000*(g.x-g.tx),1000*(g.y-g.ty),s=25,label=n+" · 처음")
        ax.scatter(1000*(g.post_x-g.tx),1000*(g.post_y-g.ty),marker="x",s=26,label=n+" · 유지 후")
    ax.axvline(0,color="grey",lw=.6)
    ax.axhline(0,color="grey",lw=.6)
    ax.legend(fontsize=8,frameon=False)
    ax.set(xlabel="가로 오차 (mm)",ylabel="세로 오차 (mm)",title="목적지 중심 추정 오차")
    finish(fig,"workspace","SO-101 작업 공간과 목적지 재관측","왼쪽은 무접촉 관절 표본과 큐브·통 배치  ·  연결 가능한 경로를 보증하지 않음  ·  오른쪽은 동일 배치에서 두 시점 비교")


def path_graphs():
    d=read("val_curves")
    geom=read("val_geometry")
    fig=plt.figure(figsize=(13,6.4))
    for panel,case in enumerate(["clear","blocked"],1):
        ax=fig.add_subplot(1,2,panel,projection="3d")
        sub=d[d.case==case]
        for i,key in enumerate("ABCD"):
            g=sub[sub.method==key]
            if not len(g):
                continue
            ax.plot(g.x*1000,g.y*1000,g.z*1000,lw=2,c=COLORS[i],label=key)
            if g.contact.notna().any():
                ax.scatter(*g[["x","y","z"]].iloc[-1].to_numpy()*1000,c="red",marker="X",s=60)
        for _,a in geom[(geom.seed==2541000)&(geom.case==case)].iterrows():
            pos=np.array([a.x,a.y,a.z])
            half=np.array([a.rx,a.ry,a.rz])
            ax.bar3d(*((pos-half)*1000),*(half*2000),alpha=.15,color="#698596" if not a["index"] else "#d45d36")
        ax.view_init(elev=25,azim=22)
        ax.set(xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)",title=("빈 경로" if case=="clear" else "직선 차단"))
        ax.legend(loc="upper left",frameon=False,ncol=2)
    finish(fig,"routes","동일한 파지 상태에서 갈라진 경로","검증 2541000  ·  선은 명령의 FK, 반투명 상자는 관측한 통과 장애물  ·  빨간 X는 복제 장면의 접촉 정지  ·  탐색 실패는 선 없음")
    fig,axes=plt.subplots(1,2,figsize=(12,5.6))
    ax=axes[0]
    g=d[(d.case=="blocked")&(d.method=="D")]
    from matplotlib.patches import Rectangle
    for j,row in g.iloc[::9].iterrows():
        ax.add_patch(Rectangle((1000*row.ly,1000*row.lz),1000*(row.hy-row.ly),1000*(row.hz-row.lz),
                               facecolor=COLORS[0],alpha=.24))
    for _,row in geom[(geom.seed==2541000)&(geom.case=="blocked")].iterrows():
        ax.add_patch(Rectangle(((row.y-row.ry)*1000,0),row.ry*2000,row.rz*2000,facecolor=COLORS[1],alpha=.2))
    ax.plot(g.y*1000,g.z*1000,c=COLORS[3],label="계획 TCP")
    ax.plot(g.actual_y*1000,g.actual_z*1000,c=COLORS[2],ls="--",label="복제 장면 TCP")
    ax.plot(g.cy*1000,g.cz*1000,c=COLORS[0],label="큐브 추정")
    ax.set_xlabel("Y (mm)")
    ax.legend(frameon=False,fontsize=9)
    decorate(ax,"D의 Y–Z 투영 · X축 생략","높이 (mm)")
    ax=axes[1]
    for i,k in enumerate("ABD"):
        c=d[(d.case=="blocked")&(d.method==k)]
        ax.plot(c.seconds,c.gap*1000,c=COLORS["ABCD".index(k)],label=k)
    ax.axhline(0,c="grey",ls="--")
    ax.set_xlabel("시간 (s)")
    ax.legend(frameon=False)
    decorate(ax,"로봇과 큐브 중 더 좁은 여유","안전 여유 차감 후 (mm)")
    finish(fig,"clearance","파지 물체와 로봇이 차지하는 공간","검증 2541000  ·  녹색은 큐브의 추정 경계, 주황색은 장애물과 통  ·  투영에서 겹쳐 보여도 3차원에서는 떨어질 수 있음")
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    x=g[[f"q{i}" for i in range(5)]].to_numpy()
    for i,(ax,y,label) in enumerate(zip(axs.flat,["rad","rad/s","rad/s²","rad/s³"],
                                     ["명령 각도","속도","가속도","저크"])):
        if i:
            x=np.diff(x,axis=0)*30
        decorate(ax,label,y)
        for j in range(5):
            ax.plot(g.seconds.iloc[i:],x[:,j],label=f"q{j+1}")
        ax.set_xlabel("시간 (s)")
    axs[0,0].legend(frameon=False,ncol=3,fontsize=8)
    finish(fig,"joints","우회 경로의 5축 명령 변화","검증 2541000  ·  D 방식, 30 Hz 유한차분  ·  집게 목표각은 고정  ·  명령 미분과 실제 관절 응답을 구분")


def analyse():
    rows,add=rates()
    sessions=read("sessions")
    controls=read("controls")
    views=read("views")
    raw=read("paths")
    static=sessions.set_index("seed")
    paths=raw[raw.rise==0].copy()
    paths["verified"]=((paths.planned==1)&(paths.physical_ok==1)).astype(int)
    paths["entire"]=((paths.verified==1)&(paths.seed.map(static.qualified)==1)&
                     (paths.seed.map(static.hold)==1)&(paths.seed.map(static.correct)==1)&
                     (paths.seed.map(static.post_correct)==1)).astype(int)
    for key in ("correct","permit","hold","qualified","post"):
        add("sessions","E",key,sessions[key])
    add("sessions","E","post_valid",sessions[sessions.post==1].post_correct)
    stats=[]
    def describe(key,method,metric,s):
        s=s.dropna()
        if len(s):
            stats.append(dict(split=key,method=method,metric=metric,n=len(s),mean=s.mean(),
                        median=s.median(),sd=s.std(),p95=s.quantile(.95),maximum=s.max(),minimum=s.min()))
    for kind,d in sessions.groupby("shape"):
        for k in ("xyz_mm","post_xyz_mm","delta_mm","slip_max","max_n"):
            describe("sessions",kind,k,d[k])
    for name,group in views.groupby("case"):
        add("refresh",name,"consistent",group.consistent)
    for name,g in read("visibility").groupby(["split","case"]):
        for field in ("old","guarded"):
            add("visibility_"+name[0],name[1],field,g[field])
    boundary=read("boundary")
    for covered,g in boundary[boundary.split=="independent"].groupby("covered"):
        for field in ("old","guarded"):
            add("boundary","covered" if covered else "visible",field,g[field])
    add("controls","forbid","false_permission",controls[~controls.case.isin(["empty","changed"])].approved)
    for case,d in controls.groupby("case"):
        add("controls",case,"approved",d.approved)
    for key,g in (("clear",paths[paths.case=="clear"]),("stress",paths[paths.case!="clear"]),
                  ("all",paths)):
        for m,d in g.groupby("method"):
            for k in ("planned","verified","ik_failed"):
                add(key,m,k,d[k].fillna(0))
            if key=="clear":
                add("sessions",m,"full",d.set_index("seed").entire.reindex(static.index,fill_value=0))
            a=d[d.planned==1]
            add(key,m,"failed_given_plan",1-a.physical_ok)
            add(key,m,"collision_given_plan",a.collision)
            add(key,m,"hazard_rejected",1-d[d.collision==1].planned)
            add(key,m,"safe_rejected",1-d[d.physical_ok==1].planned)
            for k in ("plan_ms","search_ms","check_ms","clear_mm","path_m","joint_rad","v","a","jerk",
                      "seconds","physics_ms","peak_n","slip_mm","turn_deg","tcp_mm","force_xy_n","moment_nm"):
                describe(key,m,k,d[k])
    for case,d in paths.groupby("case"):
        for m,g in d.groupby("method"):
            add("case_"+case,m,"verified",g.verified)
    for level,d in raw[(raw.method=="B") & (raw.case=="clear")].groupby("rise"):
        add("height",str(level),"planned",d.planned)
        describe("height",str(level),"clear_mm",d.clear_mm)
    pairs=paths.pivot(index=["seed","case"],columns="method",values="verified")
    add("replan","D","recovered_after_B",pairs.loc[(pairs.B==0)&(pairs.index.get_level_values("case")!="far"),"D"])
    for mode in ("sphere","aabb","obb"):
        d=paths[paths.checked==1]
        hit=d.contact.fillna("").str.contains("payload_")
        add("proxy",mode,"payload_hit_flagged",(d[hit][mode+"_mm"]<=0))
        clean=d[d.physical_ok==1]
        add("proxy",mode,"safe_flagged",clean[mode+"_mm"]<=0)
        describe("proxy",mode,"cost_ms",d[mode+"_ms"])
    save(pd.DataFrame(rows),"rates")
    save(pd.DataFrame(stats),"statistics")
    rejection=[]
    for key,g in (("initial",sessions),("after_hold",sessions[sessions.post==1]),("controls",controls)):
        prefix="post_" if key=="after_hold" else ""
        # One expected destination per scene. Multiple bins require abstention.
        g=g[g[prefix+"actual"]<=1]
        tp=int(g[prefix+"correct"].sum())
        pos=int(g[prefix+"actual"].sum())
        det=int(g[prefix+"detected"].sum())
        e=g[prefix+"xyz_mm"].dropna()
        rejection.append(dict(split=key,n=len(g),tp=tp,fp=det-tp,fn=pos-tp,
                              precision=tp/det if det else np.nan,recall=tp/pos if pos else np.nan,
                              f1=2*tp/(det+pos) if det+pos else np.nan,localized=len(e),
                              xyz_rmse_mm=np.sqrt(np.mean(e**2))))
    save(pd.DataFrame(rejection),"detection")
    return paths


def scores(paths):
    raw=read("paths")
    height=raw[(raw.case=="clear") & (raw.method=="B")]
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    for i,k in enumerate((50,70,90,110,0)):
        g=height[height.rise==k]
        y=g.clear_mm.dropna()
        axes[0].scatter(np.linspace(i-.11,i+.11,len(y)),y,s=15,color=COLORS[2] if k else COLORS[0])
        axes[1].bar(i,g.planned.mean()*100,color=COLORS[2] if k else COLORS[0])
        axes[1].text(i,g.planned.mean()*100+2,f"{g.planned.sum()}/{len(g)}",ha="center")
    for a in axes:
        a.set_xticks(range(5),["50","70","90","110","적응형"])
        a.set_xlabel("명목 상승량 (mm)")
    axes[0].axhline(0,color="#2b4053",ls="--")
    axes[1].set_ylim(0,115)
    decorate(axes[0],"경로 중 최소 잔여 거리","mm")
    decorate(axes[1],"기하 계획 통과","%")
    finish(fig,"height","높이별 통과 여유와 계획 가능성","B 경유 경로  ·  왼쪽은 수치가 있는 경로, 오른쪽은 IK 실패도 분모에 포함  ·  고정 높이는 기하 검사까지만 수행")
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.5))
    x=np.arange(4)
    for i,key in enumerate(("기본","추가 환경")):
        d=paths[paths.case.eq("clear")==bool(i==0)]
        y=d.groupby("method").verified.mean().reindex(list("ABCD"))*100
        ax=axes[0]
        bar=ax.bar(x+.32*(i-.5),y,.31,color=COLORS[i],label=key)
        ax.bar_label(bar,fmt="%.0f",padding=2)
        ax=axes[1]
        y=d.groupby("method").plan_ms.median().reindex(list("ABCD"))
        ax.bar(x+.32*(i-.5),y,.31,color=COLORS[i],label=key)
    for ax in axes:
        ax.set_xticks(x,["A 직행","B 경유","C 우회","D 양방향"])
        ax.legend(frameon=False,fontsize=9)
    decorate(axes[0],"기하 통과 및 물리 사전 검증 통과","%")
    axes[0].set_ylim(0,125)
    decorate(axes[1],"총 계획 시간 중앙값","ms")
    finish(fig,"performance","같은 관측에 적용한 네 가지 경로 계획법","경로 연구에 진입한 배치 기준  ·  추가 환경은 동일 상태의 반복 대조  ·  시간은 관측·독립 물리 시험 제외")
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.5))
    d=paths[paths.verified==0].copy()
    d["why"]=d.status.where(d.planned==0,"physics")
    for ax,part,title in [(axes[0],d.case=="clear","기본"),(axes[1],d.case!="clear","추가 환경")]:
        g=d[part].groupby(["method","why"]).size().unstack(fill_value=0).reindex(list("ABCD"),fill_value=0)
        if len(g.columns):
            g.plot(kind="bar",stacked=True,rot=0,ax=ax,color=COLORS+("#789e48","#916898","#374f5b"))
            ax.legend(fontsize=8,frameon=False)
        ax.set_xlabel("경로 방법")
        decorate(ax,title,"건수")
    finish(fig,"failures","경로 검증에서 중단된 이유","envelope 경계 여유 부족  ·  budget 탐색 한도  ·  view 재인식 보류  ·  경로 계산 전 인식 실패는 별도 집계")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,help="retrieved out1 to out6 directories")
    parser.add_argument("--prior",type=Path,help="9j version 2 output")
    args=parser.parse_args()
    setup()
    if args.source:
        collect_ramps(args.source,args.prior)
        collect_paths(args.source,5)
        collect_paths(args.source,6,True)
        copyfile(args.source/"out7/visibility.csv",OUT/"visibility.csv")
        copyfile(args.source/"out8/boundary.csv",OUT/"boundary.csv")
    b=read("boundary")
    b=b[b.split=="independent"]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for col,ax,title in zip(("old","guarded"),axes,("기존 테두리·바닥 확인","팔이 차단한 광선 추가 검사")):
        for approved,c in enumerate((COLORS[2],COLORS[1])):
            part=b[b[col]==approved]
            ax.scatter(part.angle,part.missing_pixels+1,s=22,color=c,alpha=.7,label=("보류","관측 통과")[approved])
        ax.set_yscale("log")
        ax.set_yticks([1,2,6,21,101,301],["0","1","5","20","100","300"])
        ax.set_xlabel("첫 관절 각도 (rad)")
        ax.legend(frameon=False)
        decorate(ax,title,"가려진 픽셀 수")
    finish(fig,"visibility","통의 테두리가 조금 가려져도 알 수 있을까","독립 12배치 × 13각도  ·  세로축은 가림 픽셀 수에 1을 더한 로그 눈금  ·  채점용 마스크는 두 방식의 결정 후 비교")
    ramp_graphs()
    path_graphs()
    bin_graphs()
    scores(analyse())
