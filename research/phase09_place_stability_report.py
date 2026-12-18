"""Rebuild public metrics and figures from the versioned Kaggle recordings."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from phase09_lift_report import interval,decorate,COLORS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-place-stability-v1"
FIG=ROOT/"figures/phase09/place_stability"


def table(name):
    return pd.read_csv(OUT/(name+".csv"))


def write(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")


def confusion(d,y,keys):
    rows=[]
    for key in keys:
        a=d[key]==1
        tp,fp,tn,fn=int((a&y).sum()),int((a&~y).sum()),int((~a&~y).sum()),int((~a&y).sum())
        rows.append(dict(rule=key,tp=tp,fp=fp,tn=tn,fn=fn,precision=tp/(tp+fp) if tp+fp else np.nan,
                         recall=tp/(tp+fn) if tp+fn else np.nan,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else np.nan))
    return rows


def save(fig,name,title,foot):
    fig.suptitle(title,x=.06,y=.98,ha="left",weight="bold",size=16,color="#183749")
    fig.text(.06,.02,foot,size=10,color="#455968")
    fig.tight_layout(rect=(.02,.052,.99,.94),h_pad=2.1,w_pad=2)
    fig.savefig(FIG/(name+".png"),dpi=155)
    plt.close(fig)


def sensing():
    d=table("challenge")
    keys=["top","pair","slice","surface","load_only","hybrid","stable"]
    development=table("sensors")
    write(confusion(development,development.truth==1,keys),"confusion")
    keys.append("vetted")
    matrix=pd.DataFrame(confusion(d,d.truth==1,keys))
    write(matrix,"heldout_confusion")
    fig,axes=plt.subplots(1,2,figsize=(12,6),gridspec_kw={"width_ratios":[3,5]})
    for ax,data,title in [(axes[0],matrix.set_index("rule")[["tp","fp","fn","tn"]],"판정별 혼동 행렬"),
                          (axes[1],d.groupby("case")[keys].sum(),"조건별 양성 판정 수")]:
        z=data.to_numpy()
        ax.imshow(z,cmap="Blues",aspect="auto")
        ax.set_xticks(range(z.shape[1]),data.columns,rotation=25)
        ax.set_yticks(range(len(z)),data.index)
        for (i,j),v in np.ndenumerate(z):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>z.max()*.54 else "#102637")
        ax.set_title(title,loc="left",weight="bold")
    save(fig,"sensing","안착 근거가 서로 다를 때 성공으로 판정하는가",
         "독립 정적 시험 · 조건당 8건 · 하중과 패드 신호는 합성 · 성공 보류는 음성으로 집계")

def diagnostics():
    d=table("poses")
    fig,axes=plt.subplots(2,2,figsize=(12,7.6))
    methods=["original","multistart","pitch","yaw","offset","higher"]
    for ax,(seed,x) in zip(axes[0],d.groupby("seed")):
        g=x.groupby("method")[["ik","dls"]].sum().reindex(methods)
        g.plot.bar(ax=ax,rot=20,color=COLORS[:2],width=.78)
        ax.set_xlabel("")
        ax.legend(["기존 수치 IK","감쇠 최소제곱"],frameon=False)
        decorate(ax,str(seed)+"  ·  해를 찾은 설정 수","개")
    d=table("views")
    x=d[(d.seed<2700000)].pivot(index="seed",columns="index",values="confidence")
    ax=axes[1,0]
    x.plot.bar(ax=ax,rot=0,color=COLORS,width=.78)
    ax.legend(["원점","+X","−Y","−X"],ncol=4,frameon=False,fontsize=9)
    ax.set_ylim(.5,1.06)
    ax.set_xlabel("")
    decorate(ax,"최초 보류 4건 · 시점별 큐브 후보","분류 신뢰도")
    ax=axes[1,1]
    d=table("slip")
    low=d[d.slip_ms.notna()].copy()
    for i,key in enumerate(["shear_ms","slip_ms","alarm_ms"]):
        ax.scatter(low[key],low.seed.astype(str),color=COLORS[i],s=33,
                   label=["전단 비율","상대 이동 2mm 초과","기존 경보"][i])
    ax.set_xlabel("인양 시작 후 시간 (ms)")
    ax.legend(fontsize=8,frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.02))
    ax.margins(y=.25)
    decorate(ax,"저마찰 조건 · 최초 신호","시드")
    save(fig,"diagnostics","후퇴에 도달하기 전의 병목",
         "IK는 설정당 해 존재만 집계 · 대체 자세의 완전한 작업 성공을 뜻하지 않음 · 미검출 신호는 점 생략")

def corners(d):
    """Project the leading edge of the fixed pad onto the initial horizontal closing axis."""
    from scipy.spatial.transform import Rotation
    R=Rotation.from_quat(d[["quat1","quat2","quat3","quat0"]]).as_matrix()
    a=d.iloc[0]
    axis=np.array([a.right0-a.left0,a.right1-a.left1,0.])
    axis/=np.linalg.norm(axis)
    def delta(key):
        x=d[[key+str(i) for i in range(3)]].to_numpy()
        return (x-x[0])@axis*1000
    radius=abs(axis@R)@np.array([2.,9.,8.])
    return d.assign(tcp_xy=delta("tcp"),left_xy=delta("left"),
                    corner_xy=delta("left")+radius-radius[0],
                    turn_xy=delta("left")+radius-radius[0]-delta("tcp"),
                    cube_xy=delta("cube"),rise=(d.tcp2-a.tcp2)*1000)


def comparison():
    d=table("contacts")
    e=table("example")
    fig=plt.figure(figsize=(12.6,9))
    ax=fig.add_subplot(221,projection="3d")
    axs=[fig.add_subplot(i) for i in (222,223,224)]
    for a in axs:
        a.set_xlabel("후퇴 시작 후 (초)")
    for (k,x),color in zip(e.groupby("policy"),COLORS[1::-1]):
        x=x.sort_values("second")
        for label,style in [("left","-"),("right","--"),("tcp",":")]:
            ax.plot(*[(x[label+str(i)]-x.iloc[0]["cube"+str(i)])*1000 for i in range(3)],
                    label=k+" "+label,color=color,linestyle=style,lw=2)
        for key,style in (("sat_l","-"),("sat_r","--")):
            axs[0].plot(x.second,x[key],style,color=color,label=k+" "+key[-1].upper())
        axs[1].plot(x.second,x.pitch,color=color,label=k+" 피치")
        axs[1].plot(x.second,x.left,":",color=color,label=k+" 왼쪽 힘")
    ax.set(xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)")
    ax.legend(frameon=False,fontsize=8,ncol=1,loc="upper right",bbox_to_anchor=(-.02,.92))
    ax.set_title("큐브 초기 중심에서 본 패드와 TCP")
    axs[0].axhline(0,color="gray",lw=1)
    axs[0].set_ylim(-1,19)
    decorate(axs[0],"분리 구간의 양쪽 패드 간격 · 19mm까지 확대","분리축 여유 (mm)")
    axs[1].axhline(.15,color="gray",ls="--",label="0.15 N 중단")
    decorate(axs[1],"회전과 재접촉","피치 (rad) · 접촉력 (N)")
    labels=d.seed.astype(str)
    axs[2].set_xlabel("기존 재접촉 시드")
    axs[2].bar(labels,d.tcp_xy,color=COLORS[2],label="TCP 병진")
    axs[2].bar(labels,d.turn_xy,bottom=d.tcp_xy,color=COLORS[1],label="자세·개구 기여")
    decorate(axs[2],"경보 순간, 큐브 방향으로 나온 고정 턱 모서리","수평 전진 (mm)")
    for a in axs:
        a.legend(frameon=False,ncol=2,fontsize=9)
    save(fig,"withdraw",f"기존 A와 분리 D  ·  같은 배치 {e.seed.iloc[0]}",
         "왼쪽 턱은 손목에 고정 · 자세 변화로 패드 중심과 가장자리의 전진량이 다르다. 점선은 오른쪽 패드 또는 힘.")

def workload():
    d=table("loads")
    fig,axs=plt.subplots(2,1,figsize=(11.5,6.7),sharex=True)
    for ax in axs:
        for stage,x in d.groupby("stage",sort=False):
            ax.axvline(x.time.min(),color="#acbac5",lw=.8)
            if ax is axs[0]:
                ax.text(x.time.min()+.04,.93,stage,transform=ax.get_xaxis_transform(),
                        va="top",color=COLORS[2],size=9)
    for k,c,label in zip(["left","right","load"],COLORS,["왼쪽","오른쪽","바닥 하중"]):
        axs[0].plot(d.time,d[k],label=label,color=c)
    axs[0].set_ylim(0,max(d.left.max(),d.right.max())*1.22)
    axs[0].legend(frameon=False,loc="center right")
    axs[1].plot(d.time,d.load,color=COLORS[2],lw=1,label="바닥 하중")
    axs[1].axhspan(.17,.34,alpha=.11,color=COLORS[0])
    ax=axs[1].twinx()
    ax.plot(d.time,d.jaw,lw=2,color=COLORS[1])
    ax.set_ylabel("개구 (rad)",color=COLORS[1])
    decorate(axs[0],"하강부터 안착까지의 힘","N")
    decorate(axs[1],"지지 확인과 집게 개방","바닥 하중 (N)")
    axs[1].set_xlabel("시뮬레이션 시간 (초)")
    save(fig,"load",f"바닥으로 전달된 하중  ·  시드 {d.seed.iloc[0]}",
         "연속 재실행의 센서 기록 · 아래 음영은 단일 큐브 영점 보정 하중 허용대 · 손가락 힘과 하중은 서로 다른 축의 값")


def summaries():
    d=table("test")
    stats=[]
    counts=[]
    for k,x in d.groupby("policy"):
        for key in ("started","permit","lift","hold","post","plan_planned","transfer","lower","opened",
                    "withdraw","physical","strict","vision","stable","vetted","pad_recontact","unexpected",
                    "lost","transport_drop","extra_ik","retry"):
            n=len(x)
            total=int(x[key].sum())
            low,high=interval(total,n)
            counts.append(dict(policy=k,measure=key,k=total,n=n,rate=total/n,low=low,high=high))
        for key in ("min_left","min_right","placement_mm","rotation_deg","release_mm","duration","elapsed",
                    "guard_ms","sweep_ms","left_peak","right_peak","plan_plan_ms","vision_s","top_mm"):
            if key not in x:
                continue
            v=x[key].dropna()
            if len(v):
                stats.append(dict(policy=k,variable=key,n=len(v),mean=v.mean(),sd=v.std(),
                              median=v.median(),p95=v.quantile(.95),maximum=v.max(),minimum=v.min()))
    write(stats,"statistics")
    write(counts,"rates")
    return d


def paired_counts(d):
    """Each denominator describes a different stage. No missing score is called a pass."""
    rows=[]
    scores=[]
    for name,x in d.groupby("policy"):
        for key,entered in [("started",None),("lift","permit"),("hold","lift"),("plan_planned","post"),
                            ("transfer","plan_planned"),("lower","transfer"),("opened","lower"),
                            ("withdraw","opened"),("pad_recontact","opened"),("physical","withdraw"),
                            ("strict","physical")]:
            eligible=x if entered is None else x[x[entered]==1]
            k,n=int(eligible[key].sum()),len(eligible)
            lo,hi=interval(k,n)
            rows.append(dict(policy=name,measure=key,condition=entered or "attempt",
                             k=k,n=n,rate=k/n if n else np.nan,low=lo,high=hi))
        scores.extend(dict(policy=name,scope="overall",**a)
                      for a in confusion(x,x.physical==1,["vision","stable","vetted"]))
        y=x[x.withdraw==1]
        scores.extend(dict(policy=name,scope="after_exit",**a)
                      for a in confusion(y,y.seated==1,["vision","stable","vetted"]))
    write(scores,"verdicts")
    write(rows,"conditional")
    a=d[d.policy=="A"].set_index("seed").sort_index()
    b=d[d.policy=="D"].set_index("seed").sort_index()
    assert a.index.equals(b.index) and len(a)==30
    paired=pd.DataFrame(dict(previous=a.end,updated=b.end,old_physical=a.physical,
        physical=b.physical,old_strict=a.strict,strict=b.strict,changed_physical=b.physical-a.physical,
        changed_strict=b.strict-a.strict,review=b.retry,multistart=b.extra_ik,
        phase_match=(a.opened==1)&(b.opened==1)&(b.retry==0)&(b.extra_ik==0),
        old_peak=a.left_peak,new_peak=b.left_peak,sim_change=b.duration-a.duration))
    write(paired.reset_index(),"paired")


def outcome():
    d=summaries()
    paired_counts(d)
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.7))
    keys=["started","plan_planned","transfer","opened","withdraw","physical","strict"]
    rates=d.groupby("policy")[keys].sum().T
    rates.index=["출발","경로","운반","개방","후퇴","안착","엄격"]
    rates.plot.bar(ax=axes[0],color=COLORS[1::-1],rot=0,width=.8)
    decorate(axes[0],"단계별 통과 · 전체 시도 기준","건 / 30")
    fails=d[d.physical==0].groupby(["end","policy"]).size().unstack().reindex(columns=["A","D"]).fillna(0)
    fails.plot.bar(ax=axes[1],color=COLORS[1::-1],rot=15,width=.72)
    axes[1].set_xlabel("")
    decorate(axes[1],"최초 중단 사유","건")
    for ax in axes:
        ax.legend(["기존 A","통합 D"],frameon=False,ncol=2,loc="upper center")
        ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.24)
        for bar in ax.containers:
            ax.bar_label(bar,padding=3,fmt="%g",fontsize=9)
    save(fig,"outcome","새로운 30개 배치에서의 짝지은 비교",
         "원형 15 · 사각 15 · 통합 D는 관측 보류와 IK 실패에 한해 추가 시도 · 두 조건의 개방 방식과 경보 기준 동일")

def decisions():
    """Danger is the existing physical 0.15 N stop. Classify only actually executed exits."""
    from phase09_withdraw_sweep import safe
    val=table("validation")
    old=table("regression")
    integrated=pd.concat([val[val.seed<2700000],table("retention")])
    if set(old.seed)!=set(integrated.seed) or len(integrated)!=30:
        raise ValueError("incomplete historical pairs")
    decision=[]
    rows=[]
    for r in old.itertuples():
        record=integrated[integrated.seed==r.seed].iloc[0]
        rows.append(dict(seed=r.seed,previous=r.end,now=record.end,old_physical=r.physical,
                         physical=record.physical,old_strict=r.strict,strict=record.strict,
                         retry=record.retry,extra_ik=record.extra_ik))
        for key,prefix in (("A","old_"),("D","")):
            if not r.opened or not record.opened or (key=="D" and not record.withdraw
                                                      and not record.pad_recontact):
                continue
            g={s[len(prefix):]:v for s,v in record.items() if s.startswith(prefix)}
            checks=dict(aabb=g["aabb_mm"]>0,obb=g["obb_mm"]>0,raw=g["convex_mm"]>0,guard=safe(g))
            unsafe=r.pad_recontact if key=="A" else record.pad_recontact
            decision.append(dict(seed=r.seed,policy=key,unsafe=int(unsafe),
                            **{k:int(v) for k,v in checks.items()}))
    write(rows,"history")
    write(decision,"gates")
    for group in ["A","D"]:
        sel=pd.DataFrame(decision)
        sel=sel[sel.policy==group]
        print(group,"clearance gates, 1=allow",sel.groupby("unsafe")[["aabb","obb","raw","guard"]].sum())



def extract(src):
    """Build plot data from only the numeric outputs. Leave full traces in private storage."""
    d=pd.read_csv(src/"out1/baseline_trace.csv")
    write(pd.concat([corners(x).tail(1) for seed,x in d.groupby("seed") if seed!=2611000]),"contacts")
    d=pd.read_csv(src/"out7/paired_trace.csv")
    test=table("test")
    base=test[test.policy=="A"].set_index("seed")
    updated=test[test.policy=="D"].set_index("seed")
    candidates=base.index[(base.pad_recontact==1)&(updated.physical.reindex(base.index)==1)]
    if candidates.empty:
        candidates=base.index[(base.physical==1)&(updated.physical.reindex(base.index)==1)]
    key=min(candidates)
    write(d[d.seed==key],"example")
    d=pd.read_csv(src/"out8/replay_trace.csv")
    d=d[d.stage.isin(["lower","open","withdraw","settle"])].copy()
    d["seed"]=table("replay").seed.iloc[0]
    write(d[["seed","time","stage","left","right","jaw","load"]],"loads")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--recordings",type=Path)
    arg=parser.parse_args()
    if arg.recordings:
        extract(arg.recordings)
    FIG.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":font_manager.FontProperties(
        fname=font_manager.findfont("Noto Sans CJK JP")).get_name(),"axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False})
    decisions()
    sensing()
    diagnostics()
    workload()
    comparison()
    outcome()
