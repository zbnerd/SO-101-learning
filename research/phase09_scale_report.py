"""Summarize Phase 9n Kaggle metrics only. Run from the repository root."""
from pathlib import Path
import gzip
import hashlib
import json
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase09_lift_report import interval

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/phase09-scale-v1"
FIG = ROOT / "figures/phase09/scale"
KINDS = ["bc","act","diffusion"]
KEYS = [f"{k}_{n}" for k in KINDS for n in (50,100)]
LABELS = ["BC 50","BC 100","ACT 50","ACT 100","Diffusion 50","Diffusion 100"]
BLUE, GREEN, AMBER, RED, NAVY = "#3F6DA6","#008375","#BF7006","#B53452","#152E47"


def save(fig,name,title,note):
    fig.suptitle(title,x=.04,y=.97,ha="left",fontsize=17,weight="bold")
    fig.text(.04,.023,note,fontsize=10,color="#3C5773")
    fig.tight_layout(rect=(.02,.075,.99,.90),w_pad=2.9,h_pad=2.5)
    fig.savefig(FIG/(name+".png"),dpi=145)
    plt.close(fig)


def write(rows,name):
    pd.DataFrame(rows).to_csv(DATA/(name+".csv"),index=False,float_format="%.10g")


def import_gpu(source):
    """Keep metrics and digests only. Verify the split before extracting anything."""
    body = source.read_bytes()
    report = json.loads(body)
    splits = report.pop("splits")
    for block in splits.values():
        train, validation = block.pop("train"), block.pop("validation")
        assert set(train).isdisjoint(validation)
        assert set(train+validation).isdisjoint(range(2951000,2951030))
        block.pop("files")
    assert splits == json.loads((DATA.parent/"phase09-compare-v1/splits.json").read_text())
    report["split_summary"] = splits
    report["source_sha256"] = hashlib.sha256(body).hexdigest()
    # Only the original saved GPU version can be used with these CPU runs.
    if report["source_sha256"] != json.loads((DATA/"training.json").read_text())["source_sha256"]:
        raise ValueError("Unexpected GPU version")
    assert report == json.loads((DATA/"training.json").read_text())


def training():
    runs = json.loads((DATA/"training.json").read_text())["runs"]
    rows = []
    for k in KEYS:
        v = runs[k]
        best = v["curve"][v["epoch"]-1]
        assert abs(best["validation_rad"]-v["rmse_rad"])<1e-5
        assert best["validation_rad"]==min(p["validation_rad"] for p in v["curve"])
        values = dict(key=k,epoch=v["epoch"],train_deg=np.degrees(best["train_rad"]),
                      val_deg=np.degrees(v["rmse_rad"]),moving_deg=np.degrees(v["motion_rad"]),
                      cost_s=v["curve"][-1]["seconds"],
                      peak_mib=max(w["peak_mib"] for w in v["workers"]))
        for name,error in zip(("pan","lift","elbow","flex","roll","jaw"),v["axis_rad"],strict=True):
            values[name+"_deg"]=np.degrees(error)
        rows.append(values)
    write(rows,"offline")
    df=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,3,figsize=(14,5.6))
    for ax,col,title in zip(axes,["val_deg","moving_deg","cost_s"],
                         ["검증 첫 목표 RMSE (°)","움직임 구간 RMSE (°)","14 epoch 소요 시간 (초)"]):
        for i,count in enumerate((50,100)):
            vals=df[col].values[i::2]
            bars=ax.bar(np.arange(3)+.2*(2*i-1),vals,width=.38,color=[BLUE,GREEN][i],label=f"{count}개")
            ax.bar_label(bars,fmt="%.0f" if col=="cost_s" else "%.3f",fontsize=9,padding=2)
        ax.set(xticks=range(3),xticklabels=["BC","ACT","Diffusion"],title=title,ylim=(0,df[col].max()*1.23))
    axes[0].legend(frameon=False,loc="upper left")
    save(fig,"offline","01    학습 시연을 늘리면 명령 오차는 줄고 학습 시간은 늘었다",
        "같은 13개 검증 시연의 11,053시점 중 팔 목표가 0.5° 이상 변한 3,364시점을 별도 평가했다. 두 규모의 최적화 횟수는 다르다.")


def trials():
    expert=pd.read_csv(DATA/"scale_classic.csv")
    x=pd.concat([pd.read_csv(DATA/(k+"_trials.csv")) for k in KEYS],ignore_index=True)
    assert set(expert.seed)==set(range(2951000,2951030)) and len(expert)==30
    assert len(x)==720 and set(x.seed)==set(expert.seed)
    assert set(x.key)==set(KEYS) and set(x.control)=={"hold","linear"} and set(x["mode"])=={"raw","guard"}
    assert not x.duplicated(["seed","key","control","mode"]).any()
    assert (pd.concat([expert,x]).groupby("seed").initial.nunique()==1).all()
    assert (x.groupby("seed").first_rgb.nunique()==1).all()
    assert (x.groupby(["seed","key"]).first_target.nunique()==1).all()
    modes=x.pivot(index=["seed","key","control"],columns="mode",values="steps")
    assert (modes.guard<=modes.raw).all()
    for df in (expert,x):
        assert ((df.complete<=df.placed)&(df.placed<=df.hold)&(df.hold<=df.lift)&(df.lift<=df.bilateral)).all()
    return expert,x


def aggregate(x):
    rows=[]
    fields=["key","control","mode"]
    for group,g in x.groupby(fields):
        for shape,d in [("all",g),*g.groupby("shape")]:
            assert len(d)==(30 if shape=="all" else 15)
            n=len(d)
            a=dict(zip(fields,group),shape=shape,n=n)
            for col in ("bilateral","lift","hold","placed","complete","attempts","clipped","late"):
                a[col]=d[col].sum(min_count=1)
            a["contact_alarm"]=(d.stop=="collision_alarm").sum()
            a["overload"]=(d.stop=="overload").sum()
            a["veto"]=(~d.stop.isin(["collision_alarm","overload","horizon"])).sum()
            a["horizon"]=(d.stop=="horizon").sum()
            a["reached_20mm"]=(d.closest_mm<=20).sum()
            a["pad_seen"]=(d.peak_n>0).sum()
            a["lo"],a["hi"]=interval(a["complete"],n)
            for col in ("closest_mm","max_rise_mm","sim_s","peak_n","wall_s","image_ms","inference_ms","loop_ms"):
                if d[col].notna().any():
                    a[col+"_median"]=d[col].median()
                    a[col+"_p95"]=d[col].quantile(.95)
            rows.append(a)
    write(rows,"summary")
    stops=x.groupby(fields+["stop","terminal_pairs"],dropna=False).size().rename("trials")
    write(stops.reset_index(),"stops")
    changes=[]
    for varied,(a,b) in {"control":("hold","linear"),"mode":("raw","guard"),"count":(50,100)}.items():
        fixed=[v for v in ("policy","count","control","mode") if v!=varied]
        for z,g in x.groupby(fixed):
            g=g.assign(alarm=g.stop.isin(["collision_alarm","overload"]).astype(int))
            pair=g.pivot(index="seed",columns=varied,
                         values=["complete","bilateral","closest_mm","lift","sim_s","alarm"])
            record=dict(contrast=varied,before=a,after=b,**dict(zip(fixed,z)))
            for col in ("complete","bilateral","lift"):
                change=pair[col][b]-pair[col][a]
                record[col+"_gain"]=(change>0).sum()
                record[col+"_loss"]=(change<0).sum()
            record["distance_change_mm_median"]=(pair.closest_mm[b]-pair.closest_mm[a]).median()
            record["time_change_s_median"]=(pair.sim_s[b]-pair.sim_s[a]).median()
            record["alarms_removed"]=int((pair.alarm[a]>pair.alarm[b]).sum())
            record["alarms_added"]=int((pair.alarm[b]>pair.alarm[a]).sum())
            changes.append(record)
    write(changes,"paired")
    return pd.DataFrame(rows)

def overview(expert, x, summary):
    raw=x[x["mode"]=="raw"]
    names=["FSM",*LABELS]
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for i,(control,title) in enumerate([("hold","명령 유지"),("linear","20단계 보간")]):
        ax=axes[0,i]
        for j,key in enumerate(["classic",*KEYS]):
            g=expert if j==0 else raw[(raw.control==control)&(raw.key==key)]
            color=AMBER if j==0 else (GREEN if not j%2 else BLUE)
            ax.scatter(g.closest_mm,np.linspace(j-.15,j+.15,len(g)),alpha=.6,s=14,c=color)
            ax.scatter(g.closest_mm.median(),j,c=NAVY,s=44,marker="D")
        ax.set(yticks=range(len(names)),yticklabels=names,title=f"{title}  ·  TCP와 큐브 중심의 최소 거리 (mm)",
               xlim=(0,raw.closest_mm.max()*1.05))
        ax.invert_yaxis()
        ax=axes[1,i]
        cols=["reached_20mm","bilateral","lift","hold","placed","complete"]
        mat=summary[(summary.control==control)&(summary["mode"]=="raw")&(summary["shape"]=="all")]
        counts=mat.set_index("key").loc[KEYS,cols].astype(int).values
        baseline=[(expert.closest_mm<=20).sum(),*expert[cols[1:]].sum().tolist()]
        counts=np.vstack([baseline,counts])
        ax.imshow(counts,vmin=0,vmax=30,cmap="GnBu",aspect="auto")
        for (y,c),n in np.ndenumerate(counts):
            ax.text(c,y,str(n),ha="center",va="center",color="white" if n>19 else NAVY)
        ax.set(yticks=range(len(names)),yticklabels=names,title=title+"  ·  30건 중 조건을 만족한 수",
               xticks=range(len(cols)),xticklabels=["20mm 이내","양쪽 접촉","인양","유지","안착","복귀"])
    save(fig,"task","02    명령 적용 방식에 따라 달라진 기본 정책의 도달 거리와 작업 결과",
         "FSM은 같은 대조군을 양쪽에 표시했다. 작은 점은 개별 배치, 마름모는 중앙값이다. 20mm는 진단용이다. 출발 전 보류는 성공 수에서 제외했다.")


def bundle(source):
    paths = {p["label"]:p for p in (json.loads(f.read_text()) for f in source.glob("path_*.json"))}
    assert set(paths)=={"classic","act_100","bc_100","diffusion_100"}
    b=json.dumps(paths,sort_keys=True,separators=(",",":")).encode()
    (FIG/"replay.json.gz").write_bytes(gzip.compress(b,mtime=0))


def shadow():
    df=pd.read_csv(DATA/"scale_shadow.csv")
    x=df[df.frames>0].copy()
    x["rmse_deg"]=np.degrees(x.rmse_rad)
    x["image_plus_net_s"]=(x.camera_ms+x.predict_ms)/1000
    order=["expert","persistence",*KEYS]
    values=x.groupby("key").median(numeric_only=True).loc[order]
    values["passes"]=x.groupby("key").rate_ok.sum()
    assert (x.groupby("key").size()==3).all()
    write(values.drop(columns=["seed","rate_ok"]).reset_index(),"shadow_medians")
    fig,ax=plt.subplots(1,2,figsize=(13,6))
    for panel,field,title,fmt in zip(ax,["rmse_deg","jerk"],["전문가 지시와의 차이 (RMSE, °)",
                "팔 5축의 최대 저크 (rad/s³)"],["%.3f","%.1f"]):
        v=values[field]
        bars=panel.barh(range(len(v)),v,color=[NAVY,"#A5B9C9"]+[BLUE,GREEN]*3)
        panel.set(yticks=range(len(v)),yticklabels=["전문가","현재각 유지",*LABELS],
                  xlim=(0,v.max()*1.19),title=title)
        panel.invert_yaxis()
        panel.bar_label(bars,fmt=fmt,padding=4)
    ax[1].axvline(80,color=RED,linestyle="--",label="상한 80")
    ax[1].legend(frameon=False,loc="upper right")
    save(fig,"shadow","03    후퇴 구간에서 한 시점의 오차와 연속 명령의 변화율을 비교했다",
         "각 108프레임을 확보한 개발 3건의 중앙값이다. 입력은 전문가 관측으로 고정했고, 예측 명령을 로봇에 적용하지 않았다.")


def example():
    fig,axes=plt.subplots(2,1,figsize=(12,6.7),sharex=True)
    for key,color in zip(KEYS[1::2],[BLUE,GREEN,AMBER]):
        x=pd.read_csv(DATA/(key+"_frames.csv"))
        d=x[(x.seed==2951000)&(x.control=="linear")].sort_values("frame")
        for ax,col,offset in zip(axes,["distance_mm","gap_rad"],[1,0]):
            ax.plot((d.frame+offset)/30,d[col],marker=".",label=key.split("_")[0].upper(),color=color)
    axes[0].set_ylabel("TCP와 큐브 중심 거리 (mm)")
    axes[0].legend(frameon=False,ncol=3)
    axes[1].set(xlabel="시뮬레이션 시간 (초)",ylabel="개구각 (rad)")
    save(fig,"example","04    첫 배치 2951000    큐브에 접근하는 동안 집게가 어떻게 움직였나",
         "시연 100개, 20단계 보간, 기본 감시 조건이다. 완료한 구간의 거리와 구간 시작 개구각을 표시했다. 표본 사이 선은 추세만 나타낸다.")


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next(n for n in ["Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic","DejaVu Sans"] if n in fonts)
    plt.rcParams.update({"font.family":font,"text.color":NAVY,"axes.labelcolor":NAVY,
        "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
        "axes.unicode_minus":False,"axes.edgecolor":"#A3B5C6"})
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths",type=Path,help="Folder with Kaggle scale-display/1 path JSONs")
    parser.add_argument("--gpu",type=Path,help="Verify the original Kaggle scale_gpu.json against local metrics")
    args = parser.parse_args()
    if args.gpu:
        import_gpu(args.gpu)
    if args.paths:
        bundle(args.paths)
    training()
    shadow()
    expert,x=trials()
    summary=aggregate(x)
    overview(expert,x,summary)
    example()


if __name__=="__main__":
    main()
