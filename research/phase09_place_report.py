"""Reproduce graphs and numerical checks from 9l Kaggle outputs. No simulation."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from phase09_lift_report import interval,decorate,COLORS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-place-v1"
FIG=ROOT/"figures/phase09/place"


def table(name):
    return pd.read_csv(OUT/(name+".csv"))


def write(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")


def scores(d):
    d=d.copy()
    d["seen"]=(d.correct==1)&(d.started==1)
    d["joint"]=(d.physical==1)&(d.vision==1)
    d["legacy"]=d.stable15.fillna(0)
    d["any_contact"]=(d.unexpected==1)|(d.collision==1)|(d.pad_recontact==1)
    rows=[]
    def rate(k,n,name,group):
        a,b=interval(k,n)
        rows.append(dict(group=group,metric=name,k=k,n=n,p=k/n if n else None,lo=a,hi=b))
    for label,q in [("all",d),*d.groupby("shape")]:
        for name,prior in zip("correct seen permit qualified lift hold post_correct plan_planned transfer fresh lower opened withdraw seated physical strict joint vision legacy any_contact transport_drop".split(),
                              "- - seen permit permit lift post post_correct plan_planned transfer fresh lower opened withdraw - - - - - - -".split()):
            rate(int(q[name].sum()),len(q),name,label)
            if prior!="-":
                rate(int(((q[name]==1)&(q[prior]==1)).sum()),int(q[prior].sum()),name+"|"+prior,label)
        for name in ("physical","seated"):
            pos=q[name]==1
            pred=q.vision==1
            tp=int((pos&pred).sum())
            rate(tp,int(pred.sum()),name+"_precision",label)
            rate(tp,int(pos.sum()),name+"_recall",label)
            rate(int((~pos&pred).sum()),int((~pos).sum()),name+"_fpr",label)
        end=d if label=="all" else q
        print(label,len(end),q.end.value_counts().to_dict())
    write(pd.DataFrame(rows),"rates")
    metrics="""arrival_mm release_mm rotation_deg placement_mm slip_mm carry_turn_deg peak_pad_n peak_floor_n
               joint_v joint_a axy az angular inertia_n moment_nm arr_delta_mm arr_hole_mm plan_v plan_a
               plan_jerk plan_clear_mm plan_plan_ms prefix_s transfer_s scan_s lower_s open_s withdraw_s
               settle_s vision_s elapsed duration""".split()
    groups=[("all",d),("physical",d[d.physical==1]),*d.groupby("shape")]
    val=table("validate")
    groups+=list(val.groupby(val.method+"-"+val.floor_mode+"-"+val.release))
    results=[]
    for group,q in groups:
        for metric in metrics:
            data=q[metric].dropna()
            if len(data):
                results.append(dict(group=group,metric=metric,n=len(data),mean=data.mean(),median=data.median(),
                                    sd=data.std(),p95=data.quantile(.95),maximum=data.max(),minimum=data.min()))
    write(pd.DataFrame(results),"statistics")
    tp=int(d.joint.sum())
    print("TP",tp,"camera",int(d.vision.sum()),"physical",int(d.physical.sum()),"strict",int(d.strict.sum()))


def save(fig,name,title,note):
    fig.suptitle(title,x=.075,y=.97,ha="left",weight="bold",fontsize=16,color="#17394f")
    fig.text(.075,.875,note,fontsize=10,color="#405a6b")
    fig.subplots_adjust(left=.085,right=.966,top=.778,bottom=.15,wspace=.34,hspace=.52)
    fig.savefig(FIG/(name+".png"),dpi=128)
    plt.close(fig)


def decisions():
    test=table("test")
    fixtures=table("fixtures")
    surface=table("surface")
    rows=[]
    for cohort,d,label,key in [("task",test,"physical","vision"),
            ("verified_view",test[test.withdraw==1],"physical","vision"),
            ("static",fixtures,"station_positive","visible"),
            ("floating",surface,"truth","slice_only"),("floating",surface,"truth","surface")]:
        p,y=d[key]==1,d[label]==1
        tp,tn,fp,fn=(int(x.sum()) for x in (p&y,~p&~y,p&~y,~p&y))
        rows.append(dict(cohort=cohort,prediction=key,n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,
                      precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                      f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,fpr=fp/(tn+fp) if tn+fp else None))
    write(pd.DataFrame(rows),"decisions")


def graphs():
    FIG.mkdir(parents=True,exist_ok=True)
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next(n for n in ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic","DejaVu Sans") if n in names)
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"axes.spines.top":False,
                         "axes.spines.right":False,"font.size":10,"axes.labelsize":9})
    tr=table("example")
    d=table("test")
    v=table("validate")
    fig=plt.figure(figsize=(12.4,5.8))
    ax=fig.add_subplot(121,projection="3d")
    for color,keys,name in [(COLORS[0],["x","y","z"],"TCP"),(COLORS[1],["cx","cy","cz"],"Cube")]:
        ax.plot(*(tr[keys].to_numpy().T*1000),lw=2,color=color,label=name)
    ax.set(xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)")
    ax.view_init(23,27)
    ax.legend(frameon=False,fontsize=9)
    ax=fig.add_subplot(122)
    decorate(ax,"하강에서 후퇴까지","작업대 기준 높이 (mm)")
    frame=tr[tr.stage.isin(["lower","open","withdraw","settle"])]
    ax.plot(frame.time,frame.z*1000,label="TCP",color=COLORS[0])
    ax.plot(frame.time,frame.cz*1000-14,label="큐브 중심 − 14 mm",color=COLORS[1])
    ax.axhline(4,color="gray",ls=":",label="통 바닥")
    ax.set_xlabel("시뮬레이션 시간 (s)")
    ax.legend(frameon=False)
    save(fig,"journey","큐브가 멈춘 뒤 열린 집게만 상승한다","Validation 2601000   /   왼쪽은 기준 좌표계의 물리 궤적, 오른쪽 큐브 높이는 기울기를 생략한 근사값")

    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
    decorate(a,"패드별 법선력과 접선력","접촉력 (N)")
    take=tr[tr.stage=="transfer"]
    for key,color,style in zip(["left","right","left_t","right_t"],COLORS,["-","--","-","--"]):
        a.plot(take.time,take[key],label=key,color=color,ls=style)
    a.legend(ncol=2,frameon=False)
    a.set(xlabel="시간 (s)",ylim=(-.15,4.7))
    decorate(b,"해제 직전과 직후","힘 (N)")
    zoom=frame[frame.stage.isin(["lower","open"])]
    zoom=zoom[zoom.time>zoom.time.max()-2.7]
    for i,k in enumerate(("left","right","load")):
        b.plot(zoom.time,zoom[k],color=COLORS[i],label=k)
    twin=b.twinx()
    twin.plot(zoom.time,zoom.jaw,ls="--",color="#845e8c")
    twin.set_ylabel("개구각 (rad)",color="#845e8c")
    b.set_xlabel("시간 (s)")
    b.legend(ncol=3,frameon=False,loc="upper center")
    b.set_ylim(-.2,4.6)
    save(fig,"contact","바닥 지지를 확인한 후 패드 하중을 푼다","Validation 2601000   /   접선력은 적분 구간 끝에서 채점했다. 오른쪽 점선은 그리퍼 각도다.")

    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
    decorate(a,"개방 시작점 대비 두 패드의 수평 이동","이동 (mm)")
    pad=table("pads")
    for i,(key,g) in enumerate(pad.groupby("release")):
        for j,k in enumerate(["L","R"]):
            a.plot(g.seconds,g[k],color=COLORS[i],ls="--" if j else "-",label=key+" "+k)
    a.legend(ncol=2,frameon=False)
    a.set_xlabel("개방 시작 이후 (s)")
    decorate(b,"개방 후 큐브 이동과 회전","회전 (°)")
    for i,(key,g) in enumerate(v[(v.method=="B")&(v.floor_mode=="depth")].groupby("release")):
        b.scatter(g.release_mm,g.rotation_deg,s=55,color=COLORS[i],label=key+"  n="+str(g.release_mm.count()))
    b.legend(frameon=False)
    b.set_xlabel("수평 이동 (mm)")
    save(fig,"jaws","팔 위치 보정은 두 패드를 모두 움직인다","왼쪽은 동일한 원형 통 배치, 오른쪽은 개방을 시작한 시도만 표시한다. C는 사각 통 두 건을 검사에서 보류했다.")

    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.6))
    decorate(a,"독립 Test의 누적 진행","시도 수")
    vals=[(d[k]==1).sum() for k in ("started","permit","hold","plan_planned","transfer","lower","opened","withdraw","physical","strict")]
    bars=a.bar(["접근","폐쇄¹","유지","승인","운반","지지","분리","후퇴","성공","엄격"],vals,color=[COLORS[2]]*5+[COLORS[0]]*4+[COLORS[1]])
    a.bar_label(bars)
    a.set_ylim(0,34)
    decorate(b,"종료 이유별 전체 실패","건수")
    failures=d[d.physical==0].end.replace({"sticky":"후퇴 중 재접촉","scene":"장면 확인 실패",
                                            "plan_goal_ik":"목표 IK 실패"}).value_counts()
    bars=b.bar(failures.index,failures,color=COLORS[1])
    b.bar_label(bars)
    b.tick_params(axis="x",rotation=0,labelsize=9)
    b.set_ylim(0,max(2,failures.max()+1 if len(failures) else 2))
    save(fig,"outcomes","인식부터 안착까지 모든 시도를 분모에 포함한다","독립 Test 30건   /   ¹ 양쪽 접촉에 따른 인양 허가. 엄격 기준은 폐쇄 때의 밀림과 선행 단계까지 검사한다.")

    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
    decorate(a,"네 배치에서 한 조건씩 교체","물리 성공 (건)")
    keys=["B-fixed-B","B-depth-A","B-depth-B","B-depth-C","D-depth-B"]
    g=v.groupby(v.method+"-"+v.floor_mode+"-"+v.release).physical.sum()
    bars=a.bar(["고정 높이","빠른 개방","기준 조합","팔 보정","RRT"],g.loc[keys],color=[COLORS[2],COLORS[2],COLORS[0],COLORS[2],COLORS[2]])
    a.bar_label(bars)
    a.set_ylim(0,4.7)
    decorate(b,"통 중심에서 최종 큐브 중심까지","배치 오차 (mm)")
    for k,(key,g) in enumerate(d[d.physical==1].groupby("shape")):
        b.scatter(g.seed-2611000,g.placement_mm,label=key,color=COLORS[k],s=38)
    b.set(xlabel="Test 시드 − 2611000",ylim=(0,max(1,d.placement_mm.max()*1.35)))
    b.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"comparison","Validation에서 조합을 고정한 뒤 새 배치에서 측정했다","왼쪽은 동일 배치의 대조 실험이다. 오른쪽은 전체 물리 성공 조건을 만족한 경우만 표시한다.")

    grid=table("patch")
    fig,axes=plt.subplots(1,3,figsize=(12,5))
    for ax,(seed,case),name in zip(axes,[(2621000,"empty"),(2621001,"empty"),(2621001,"occupied")],
                                   ["원형 통","사각 통","사각 통 내부 점유"]):
        z=grid[(grid.seed==seed)&(grid.case==case)].iloc[:,4:].to_numpy()
        im=ax.imshow(np.ma.masked_less(z,0),extent=(-122.5,122.5,-122.5,122.5),origin="lower",
                     cmap="viridis",vmin=0,vmax=50)
        ax.set(title=name,xlabel="ΔX (mm)",ylabel="ΔY (mm)",facecolor="#d4dae1")
        ax.add_patch(plt.Rectangle((-40,-40),80,80,fill=False,lw=1.6,ec="white",ls="--"))
        if case=="empty":
            ax.plot(0,0,"w+",ms=11)
    save(fig,"floor","통의 외벽과 내려놓을 바닥을 분리한다","센서 대조군   /   5 mm 격자 최고점. 보라는 바닥, 청록은 점유, 노랑은 테두리, 회색은 미관측. 점선 안쪽을 검사한다.")


    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.2))
    contacts=table("stop_contacts")
    contacts=contacts.groupby("seed",as_index=False).agg({"withdraw_frames":"max","normal_n":"sum"})
    decorate(a,"왼쪽 패드에서 재접촉한 5건","정지 시 법선력 (N)")
    bars=a.bar([str(x) for x in contacts.seed],contacts.normal_n,color=COLORS[1])
    a.axhline(.15,ls="--",color="#243849")
    a.bar_label(bars,labels=[str(x)+"f" for x in contacts.withdraw_frames])
    a.set_ylim(0,.205)
    a.tick_params(axis="x",labelsize=8)
    decorate(b,"높이 단면과 상부 깊이 검사","안착으로 분류한 수 / 16")
    summary=table("surface").groupby("gap_mm")[["slice_only","surface"]].sum()
    x=np.arange(len(summary))
    for i,label in enumerate(("slice_only","surface")):
        b.bar(x+(i-.5)*.34,summary[label],width=.34,color=COLORS[2*i],label=("단면","상부 추가")[i])
    b.set_xticks(x,labels=[f"{z:g}" for z in summary.index])
    b.set_ylim(0,22)
    b.set_xlabel("큐브 바닥과 지지면 사이 거리 (mm)")
    b.legend(frameon=False,ncol=2)
    save(fig,"risks","후퇴 접촉과 공중 오판을 각각 검증했다","왼쪽 점선은 0.15 N 중단선, f는 후퇴 프레임이다. 오른쪽 정지 영상에서는 간격 0 mm만 지지 상태다.")


def excerpt(folder):
    src=pd.read_csv(folder/"validate_trace.csv")
    rows=src[(src.method=="B")&(src.floor_mode=="depth")]
    tr=rows[rows.release=="B"]
    columns="frame time stage x y z cx cy cz jaw left right load left_t right_t slip_mm".split()
    write(tr[columns],"example")
    out=[]
    for method,g in rows[rows.stage=="open"].groupby("release"):
        q=pd.DataFrame({"release":method,"seconds":g.time-g.time.min()})
        for k,pad in zip("LR","lr"):
            xy=g[[pad+"x",pad+"y"]].to_numpy()
            q[k]=np.linalg.norm(xy-xy[0],axis=1)*1000
        out.append(q)
    write(pd.concat(out),"pads")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation-dir",type=Path)
    args=parser.parse_args()
    if args.validation_dir:
        excerpt(args.validation_dir)
    scores(table("test"))
    decisions()
    graphs()
