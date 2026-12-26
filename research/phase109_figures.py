"""Plots consume logged outcomes only. Never feed outcome or geometry back into selection."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from phase109_score import read,OUT,KG,json,np

mpl.rcParams.update({'font.family':['Noto Sans CJK KR','DejaVu Sans'],'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5db',
    'text.color':'#122f43','axes.labelcolor':'#264c63','xtick.color':'#42596a','ytick.color':'#42596a'})
ink='#14354a'
green='#007f78'
rose='#b54840'
blue='#2655ad'
gold='#bd7a18'
gray='#d6e0e7'

def axes_style(ax):
    ax.grid(alpha=.3,color='#bacad2')
    ax.set_axisbelow(True)
def header(fig,title,detail):
    fig.text(.058,.948,title,fontsize=20,weight='bold',va='top')
    fig.text(.059,.892,detail,fontsize=11.5,color='#436278',va='top')
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,facecolor='white')
    plt.close(fig)
def paths():
    fig=plt.figure(figsize=(12,9.4))
    header(fig,'같은 시작과 목표에서 갈라진 운반 경로','SO-101   /   Phase 10.9     •     위쪽은 fork 장면의 계획 TCP, 아래쪽은 6개 개발 장면의 MuJoCo 실행 결과')
    d=json.loads((OUT/'scenes/fork.json').read_bytes())
    xy=fig.add_axes([.11,.537,.345,.26])
    yz=fig.add_axes([.575,.537,.35,.26])
    lines=[]
    for name,label,color,style in [('direct','직접 · 거부',rose,'--'),('left','왼쪽',blue,'-'),('right','오른쪽',green,'-'),
                                  ('above','위쪽',gold,'-'),('mean','좌우 관절각 평균','#8140a9','-.')]:
        r=next(x for x in d['rows'] if x['name']==name)
        x,y,z=np.array(r['tcp']).T*1000
        lines.append(xy.plot(x,y,style,color=color,lw=2.3,label=label)[0])
        yz.plot(-y,z,style,color=color,lw=2.3)
    for ax,a,b in [(xy,x,y),(yz,-y,z)]:
        ax.scatter(a[[0,-1]],b[[0,-1]],s=38,c=ink,zorder=10)
        axes_style(ax)
    X,W,H=np.array(r['wall'])*1000
    xy.add_patch(Rectangle((X-W/2,-21),W,24,color=ink,alpha=.85,zorder=8))
    yz.add_patch(Rectangle((-3,0),24,H,color=ink,alpha=.85,zorder=8))
    xy.set(xlabel='X  (mm)',ylabel='Y  (mm)',ylim=(-256,185))
    xy.annotate('시작',(x[0]-42,y[0]-7))
    xy.annotate('목표',(x[-1]+46,y[-1]-14))
    yz.set(xlabel='진행 방향  −Y  (mm)',ylabel='높이 Z  (mm)',ylim=(0,210))
    xy.set_title('위에서 본 경로',loc='left',fontsize=13,weight='bold')
    yz.set_title('옆에서 본 경로',loc='left',fontsize=13,weight='bold')
    yz.text(32,28,'장애물 68 mm',color=ink,fontsize=10)
    fig.legend(handles=lines,ncol=5,loc='center',bbox_to_anchor=(.51,.436),frameon=False)
    ax=fig.add_axes([.184,.087,.748,.288])
    names=['direct','left','right','above','mean','rrt','rules','kmeans']
    cases=['clear','inner','outer','fork','over','sealed']
    rows=read(OUT/'selections.csv')
    for j,name in enumerate(names):
        count=0
        for i,c in enumerate(cases):
            r=next(x for x in rows if x['case']==c and x['method']==name)
            ok=r['strict']=='1'
            count+=int(ok)
            text,color=('완료',green) if ok else ('HOME 실패',rose) if r['issued']=='1' else ('쌍 없음','#edeff1') if r['stop']=='pair_unavailable' else ('거부',gray)
            ax.add_patch(Rectangle((i-.48,j-.45),.96,.9,color=color,lw=0))
            ax.text(i,j,text,ha='center',va='center',fontsize=10,color='white' if r['issued']=='1' else '#426073')
        ax.text(6,j,f'{count} / 6',ha='center',va='center',weight='bold')
    ax.set(xlim=(-.5,6.5),ylim=(7.5,-.5))
    ax.set_xticks(range(7),['대조','오른쪽만','왼쪽·위','세 방향','위쪽만','차단','Strict'])
    ax.set_yticks(range(8),['직접 5차식','고정 왼쪽','고정 오른쪽','고정 위쪽','좌우 평균','RRT-Connect','규칙 선택','k-means'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.06,.03,'완료는 제한 시간 안에 안착·HOME·Strict를 모두 만족한 경우다. 평균은 양쪽 명목 경유점이 모두 승인된 경우에만 검사했다.',fontsize=10,color='#48677b')
    finish(fig,'paths')

def look():
    old=json.loads((OUT/'old/audit.json').read_bytes())
    data=json.loads((OUT/'audit.json').read_bytes())
    fig=plt.figure(figsize=(12,7.7))
    header(fig,'실행 순서가 가렸던 관측 기회','Train 500장면에서 고정 자세를 선택하고 Validation 100장면에서 평가했다. 관측 성공과 실제 운반 완료는 별도 지표다.')
    ax=fig.add_axes([.163,.19,.309,.55])
    methods=['fixed_ok','old_fixed','previous_budget','any_constant','four','oracle']
    vals=[data['policy'][k]['ok'] for k in methods]
    ax.barh(range(6),vals,color=[green,green,blue,ink,ink,ink],height=.59)
    for j,v in enumerate(vals): ax.text(v+1.6,j,str(v),va='center',weight='bold')
    ax.set_yticks(range(6),['새 고정 shoulder','이전 minus_turn','이전 2회 규칙','고정 3종 최선','규칙 포함 4종 최선','전체 8종 최선'])
    ax.set(xlim=(0,90),ylim=(5.6,-.65),xlabel='관측 성공 장면 수  /  100')
    ax.set_title('단일 자세와 사후 상한',loc='left',fontsize=13,weight='bold',pad=16)
    ax.grid(axis='x',alpha=.2)
    ax.set_axisbelow(True)
    ax=fig.add_axes([.59,.19,.35,.55])
    ks=[4,8,16,32]
    for j,(source,marker) in enumerate([(old,'--'),(data,'-')]):
        for k,c in [('labels',green),('other',rose)]:
            vals=[source['best_of_k_rad']['kmeans_'+str(n)][k] for n in ks]
            ax.plot(range(4),vals,ls=marker,c=c,lw=2.1,marker='o',label=('기존' if j==0 else '재수집')+(' 전체' if k=='labels' else ' minus 제외'))
            ax.text(3.12,vals[-1],f'{vals[-1]:.4f}',color=c,fontsize=10,va='center')
    ax.set_xticks(range(4),ks)
    ax.set(xlim=(-.18,3.94),ylim=(0,.122),ylabel='축별 RMSE 평균  (rad)',xlabel='후보 수 K')
    ax.set_title('k-means 종점 오차',loc='left',fontsize=13,weight='bold',pad=16)
    ax.legend(frameon=False,fontsize=9,loc='upper right')
    axes_style(ax)
    fig.text(.06,.055,'사후 최선은 각 장면의 판정을 모두 알고 있을 때의 상한이다. RMSE는 검증 정답마다 가장 가까운 후보로 계산했다.',fontsize=10,color='#48677b')
    finish(fig,'observation')

def diagnoses():
    fig=plt.figure(figsize=(12,7.5))
    header(fig,'어깨 링크와 원형 통에서 발생한 운반 거부','가상 적재물 기준 7장면 · 78후보 · 234개 오프셋 검사     /     원본 검사기와 사후 형상 검사에서 남은 여유')
    ax=fig.add_axes([.19,.234,.739,.535])
    summary=read(OUT/'carry.csv')
    for j,r in enumerate(summary):
        x=float(r['min_residual_mm'])
        y=float(r['min_bound_mm'])
        ax.barh(j,x,color=rose,height=.49)
        ax.barh(j,y,color=green,height=.49)
        ax.text(x-.28,j,f'{x:.2f}',ha='right',va='center',color=rose)
        ax.text(y+.28,j,f'+{y:.3f}',ha='left',va='center',color=green)
    ax.set_yticks(range(len(summary)),[r['track'][:-2] for r in summary])
    ax.set(ylim=(6.6,-.6),xlim=(-19.5,15.5),xlabel='요구 여유를 뺀 거리  (mm)')
    ax.axvline(0,color=ink,linewidth=.9)
    ax.grid(axis='x',alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(handles=[Rectangle((0,0),1,1,color=rose,label='원본 외곽 기준 최솟값'),
                       Rectangle((0,0),1,1,color=green,label='개별 형상으로 계산한 하한의 최솟값')],
              loc='lower center',bbox_to_anchor=(.5,1.),ncol=2,frameon=False)
    fig.text(.064,.084,'음수는 외곽 검사 거부를 뜻한다. 양수는 검사한 자세에서 얻은 사후 하한이며 연속 움직임의 안전을 보증하지 않는다.',color='#436278')
    fig.text(.064,.041,'최소 하한은 약 0.003 mm다. 모든 기각 경로의 실제 발행 횟수는 0회다.',color='#436278')
    finish(fig,'clearance')

if __name__=='__main__':
    paths()
    if (OUT/'audit.json').exists(): look()
    if (OUT/'carry.csv').exists(): diagnoses()
