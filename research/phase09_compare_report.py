"""Summarize retrieved private 9n CPU metrics. No policy execution."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phase09_lift_report import interval

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-compare-v1"
FIG=ROOT/"figures/phase09/compare"
NAVY,TEAL,BLUE,AMBER,ROSE="#152E47","#007F78","#2E65A6","#C2740D","#A93854"
MODELS=["bc","act","diffusion"]
NAMES=["BC","ACT","Diffusion"]
COLORS=[BLUE,AMBER,ROSE]


def load(key):
    return pd.read_csv(DATA/(key+".csv"))


def write(df,key):
    df.to_csv(DATA/(key+".csv"),index=False,float_format="%.9g")


def paired(split):
    classic=load("classic_"+split)
    frozen=load("frozen_"+split)
    assert not frozen.duplicated(["seed","policy","mode"]).any()
    assert not classic.seed.duplicated().any()
    both=pd.concat([classic,frozen],ignore_index=True)
    assert (both.groupby("seed").size()==7).all()
    assert (both.groupby("seed").initial.nunique()==1).all()
    assert (frozen.groupby("seed").first_rgb.nunique()==1).all()
    assert (frozen.groupby(["seed","policy"]).first_target.nunique()==1).all()
    trace=load("onset_"+split)
    cols=["seed","policy","frame"]
    g=trace[trace["mode"]=="guard"]
    raw=trace[trace["mode"]=="raw"]
    pair=g.merge(raw,on=cols,validate="1:1")
    assert len(pair)==len(g)
    for k in ("rgb","target"):
        assert pair[k+"_x"].equals(pair[k+"_y"])
    return classic,frozen,raw,len(pair)


def aggregate():
    rows=[]
    for split in ("check","test"):
        a,b,_,count=paired(split)
        print(split,len(a),"paired prefix",count)
        for key,d in pd.concat([a,b],ignore_index=True).groupby(["policy","mode"]):
            for shape,x in [("all",d),*d.groupby("shape")]:
                n=len(x)
                passed=int(x.complete.sum())
                lo,hi=interval(passed,n)
                row=dict(split=split,shape=shape,policy=key[0],mode=key[1],n=n,
                         success=passed,rate=passed/n,lo=lo,hi=hi)
                for col in ("bilateral","lift","hold","placed","physical","strict","home","clipped","late","attempts"):
                    row[col]=x[col].sum(min_count=1)
                for col in ("sim_s","elapsed","guard_ms","closest_mm","inference_ms","loop_ms","observe_ms"):
                    if x[col].notna().any():
                        row[col+"_median"]=x[col].median()
                        row[col+"_p95"]=x[col].quantile(.95)
                rows.append(row)
    write(pd.DataFrame(rows),"summary")
    x=load("frozen_test")
    stops=x.groupby(["policy","mode","stop","terminal_pairs"],dropna=False).size()
    write(stops.rename("attempts").reset_index(),"stops")
    a=load("shadow_frames")
    records=[]
    for k,b in a.groupby("policy"):
        records.append(dict(policy=k,n=len(b),rmse_deg=np.degrees(np.sqrt(b.mse_rad2.mean())),
            jaw_mae_deg=np.degrees(b.jaw_rad.mean()),outside=b.outside.sum(),
            too_fast=b.too_fast.sum(),camera_ms=b.camera_ms.median(),
            predict_ms=b.predict_ms.median() if b.predict_ms.notna().any() else None,
            predict_p95=b.predict_ms.quantile(.95),loop_p95=(b.predict_ms+b.camera_ms).quantile(.95)))
    write(pd.DataFrame(records),"shadow_metrics")


def save(fig,key,title,note):
    fig.suptitle(title,ha="left",x=.04,y=.97,weight="bold",fontsize=17)
    fig.text(.04,.025,note,fontsize=10,color="#445E75")
    fig.tight_layout(rect=(.02,.065,.995,.91),w_pad=3,h_pad=2.4)
    fig.savefig(FIG/(key+".png"),dpi=145)
    plt.close(fig)


def outcomes():
    a,b,raw,count=paired("test")
    fig,axes=plt.subplots(2,2,figsize=(13.7,8.1))
    low=axes[0,0]
    x=pd.concat([a,b],ignore_index=True)
    names=["FSM"]+[n+" · "+m for n in NAMES for m in ("기본","감시")]
    groups=[x[x.policy=="classical"]]+[x[(x.policy==k)&(x["mode"]==m)] for k in MODELS for m in ("raw","guard")]
    for i,g in enumerate(groups):
        n=len(g)
        v=int(g.complete.sum())
        l,h=interval(v,n)
        c=TEAL if i==0 else COLORS[(i-1)//2]
        low.plot([100*l,100*h],[i,i],lw=3,color=c,alpha=.55)
        low.scatter([100*v/n],[i],c=c,s=55,clip_on=False)
        low.text(105,i,f"{v}/{n}",va="center",ha="left",color=c,weight="bold")
    low.set(yticks=np.arange(7),yticklabels=names,xlim=(-3,122),xticks=[0,25,50,75,100],
            title="안착과 HOME 완료율  ·  Wilson 95% 구간 (%)")
    low.invert_yaxis()
    ax=axes[0,1]
    for i,g in enumerate(groups[1:]):
        ax.scatter(g.sim_s,np.linspace(i-.17,i+.17,len(g)),color=COLORS[i//2],alpha=.45,s=15)
        ax.scatter([g.sim_s.median()],[i],s=50,c=NAVY,marker="D")
    ax.set(yticks=np.arange(6),yticklabels=names[1:],title="정지까지 시뮬레이션 시간  ·  ◆ 중앙값 (초)")
    ax.invert_yaxis()
    ax=axes[1,0]
    for i,k in enumerate(MODELS):
        g=raw[raw.policy==k]
        s=g.groupby("frame").delta_deg.agg(["median","count"])
        s=s[s["count"]>=len(a)/2]
        ax.plot(s.index/30,s["median"],"o-",color=COLORS[i],ms=3,label=NAMES[i])
    ax.legend(frameon=False)
    ax.set(title="기본 정책의 팔 5축 목표 변위 RMS 중앙값 (°)",xlabel="시뮬레이션 시간 (초)")
    ax=axes[1,1]
    stops=["command_range","robot_bin","robot_table","self","joint_limit"]
    tags=["명령 한계","통 접촉","탁자 접촉","자기 접촉","관절 한계"]
    offset=np.zeros(6)
    cats=[g.terminal_pairs.fillna(g.stop) for g in groups[1:]]
    for i,k in enumerate(stops):
        n=np.array([(c==k).sum() for c in cats])
        if n.sum()==0:
            continue
        ax.barh(range(6),n,left=offset,label=tags[i],color=[TEAL,BLUE,AMBER,ROSE,NAVY][i])
        for j,nn in enumerate(n):
            if nn: ax.text(offset[j]+nn/2,j,str(nn),ha="center",va="center",color="white",weight="bold")
        offset+=n
    assert (offset==len(a)).all()
    ax.set(yticks=np.arange(6),yticklabels=names[1:],title="종료 시점의 거부 사유 또는 접촉 쌍 (건)")
    ax.invert_yaxis()
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=4,frameon=False,fontsize=9)
    save(fig,"comparison","01    같은 30개 배치에서 비교한 정적 큐브 작업",
         "기본 정책도 물리 접촉 경보에서 종료한다. 목표 변위는 첫 24프레임 중 15건 이상 남은 시점만 표시했다.")


def shadow():
    m=load("shadow_metrics").set_index("policy").loc[MODELS+["persistence"]]
    a=load("shadow_frames")
    fig,axes=plt.subplots(1,3,figsize=(14,5.2))
    for ax,key,title in zip(axes[:2],["rmse_deg","too_fast"],["6축 명령 오차 RMSE (°)","직전 목표 대비 팔 속도 한계 초과 (건)"]):
        vals=m[key].to_numpy()
        bars=ax.bar(range(4),vals,color=COLORS+[TEAL],width=.65)
        ax.bar_label(bars,fmt="%.2f" if key=="rmse_deg" else "%d",padding=2)
        ax.set(xticks=range(4),xticklabels=NAMES+["현재각"],title=title,ylim=(0,1.18*max(vals.max(),.01)))
    ax=axes[2]
    for i,k in enumerate(MODELS):
        g=a[a.policy==k]
        s=np.sort(g.camera_ms+g.predict_ms)
        ax.plot(s,np.arange(1,len(s)+1)/len(s),label=NAMES[i],color=COLORS[i],lw=2)
    ax.axvline(1000/30,color=NAVY,ls="--",label="33.33ms")
    ax.set_xscale("log")
    ax.set_xticks([20,30,40,60,100,200],labels=["20","30","40","60","100","200"])
    ax.legend(frameon=False)
    ax.set(xlabel="한 프레임의 처리 시간 (ms)",ylabel="누적 비율",title="카메라와 추론의 합  ·  검사 제외")
    save(fig,"withdraw","02    전문가 후퇴 시점에서 한 명령씩 예측한 결과",
         "동일한 전문가 이력과 영상을 제공했다. 예측 명령은 실행하지 않았으며 후퇴 성공과 전체 경로 검사 시간은 따로 평가한다.")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next(n for n in ["Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic","Noto Sans CJK SC","DejaVu Sans"] if n in fonts)
    plt.rcParams.update({"font.family":font,"text.color":NAVY,"axes.labelcolor":NAVY,
        "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
        "axes.unicode_minus":False,"axes.edgecolor":"#A3B5C6"})
    aggregate()
    outcomes()
    shadow()
