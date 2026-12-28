"""Korean plots, all values derived from sealed tables."""
from matplotlib.patches import Rectangle
import numpy as np
from phase109_firstplot import page,label,ink,navy,red,teal,dim,plt,chart
from phase109_pairset import ROOT,read
OUT=ROOT/'results/phase10-clearance-v1'


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def calibration():
    data=read(OUT/'quantiles.csv')
    obs=read(ROOT/'results/phase10-first-v1/errors.csv')
    track=read(OUT/'panlogs/tracking.csv')
    fig,p=page('시뮬레이션의 어깨 여유를 정한 두 측정',
        '점선은 적용한 여유, 곡선은 해당 오차 이하인 장면의 비율  ·  정지 거부와 관측 불가는 오차 0으로 넣지 않았다.')
    for j,(part,k,name,limit,rows,c) in enumerate([
        ('measure','outside_mm','통 중심 오차와 반경 과소추정의 합',4,obs,navy),
        ('calibration','peak_mm','장면별 어깨 모서리 추종 오차 상한',3,track,teal)]):
        x=.075+j*.478
        q,=[r for r in data if r['metric']==k and r['part']==part]
        a=sorted(float(r[k]) for r in rows if r['part']==part and r[k])
        title=name+f"  ({len(a)}/{q['n']}건)"
        label(p,x+.182,.751,title,12,ink,True)
        ax=chart(fig,[x,.34,.37,.344])
        ax.step([0,*a,4.25],[0,*np.arange(1,len(a)+1)/len(a)*100,100],where='post',color=c,lw=2.7)
        ax.axvline(limit,ls='--',color=red,lw=1.8)
        ax.set(xlim=(0,4.25),ylim=(0,105),xticks=[0,1,2,3,4],yticks=[0,25,50,75,100])
        ax.set_yticklabels(['0','25','50','75','100%'])
        ax.set_xlabel('mm',color=dim)
        label(p,x+.182,.218,f"95백분위  {float(q['p95']):.3f}     최대  {float(q['maximum']):.3f}     적용  {limit} mm",11,c,True)
    label(p,.049,.115,'통 반경 하한 105 mm  +  기존 링크 여유 14 mm (관측 4 mm 포함)  +  추종 3 mm  =  기본 필요 거리 122 mm',13,ink,True,'left')
    label(p,.049,.053,'관측 불확실성이나 통 반경이 더 크면 그 값을 쓴다. 실물의 백래시와 캘리브레이션 오차는 이 측정에 포함되지 않았다.',10,dim,False,'left')
    save(fig,'allowance')


def outcome():
    data=read(OUT/'results.csv')
    matrix={(r['part'],r['group'],r['policy']):r for r in data}
    fig,p=page('같은 배치에서 안착과 HOME까지 끝낸 비율',
        '엄격한 완료만 집계  ·  통과 가능 장면은 122 mm 방위각 근사로 한 번 정해 두 방식에 똑같이 적용했다.')
    for i,(part,title) in enumerate([('dev','개발 60건'),('test','새 시드 60건')]):
        x=.053+i*.476
        label(p,x,.748,title,15,ink,True,'left')
        for j,(group,name) in enumerate([('all','전체 장면'),('passable','어깨 통과 가능 장면')]):
            y=.664-.277*j
            label(p,x,y,name,12,dim,True,'left')
            for z,(policy,color,txt) in enumerate([('baseline',navy,'131 mm'),('candidate',teal,'122 mm')]):
                pos=y-.077-.078*z
                r=matrix[part,group,policy]
                pct=float(r['percent'])
                label(p,x,pos,txt,11,color,True,'left')
                for width,clr in [(1,'#e6edf2'),(pct/100,color)]:
                    p.add_patch(Rectangle((x+.078,pos-.019),.202*width,.038,fc=clr,lw=0))
                label(p,x+.404,pos,f"{r['recovered']}/{r['n']}  ({pct:.1f}%)",11,color,True,'right')
    label(p,.049,.091,'가림판 없이 큐브와 통의 위치를 모두 무작위로 배치했다. 어깨 판정은 배치 분석용이며 실제 경로를 승인하지 않는다.',11,dim,False,'left')
    save(fig,'outcome')


def evidence():
    data=read(OUT/'visibility.csv')
    reasons={'frontal_obstacle':'전면 장애물 신호','below_component':'검출 최소 크기 미달',
             'misclassified':'다른 물체로 분류','block_unconfirmed':'블록 확신 부족',
             'no_visible_pair':'동시 확인 없음','mixed_evidence':'시점별 증거 불일치'}
    fig,p=page('관측 단계에서 멈춘 14장면의 실제 픽셀',
          '상단 카메라에서 가장 잘 보인 블록 픽셀과 가림 없는 예상치  ·  두 물체가 모두 visible로 식별된 횟수는 전체 관측 프레임과 비교했다.')
    for x,name in [(.105,'시드'),(.325,'블록 가시 비율'),(.528,'픽셀 수'),(.667,'동시 식별'),(.843,'원장상 구분')]:
        label(p,x,.775,name,11,dim,True)
    for j,r in enumerate(sorted(data,key=lambda v:(v['group'],v['seed']))):
        y=.72-.044*j
        if j%2==0:
            p.add_patch(Rectangle((.04,y-.021),.92,.042,fc='#f2f6f9',lw=0))
        ratio=int(r['seen'])/int(r['possible'])
        color=teal if ratio==1 else red
        label(p,.105,y,r['seed'],10,ink,True)
        for w,c in [(1,'#dce5ec'),(ratio,color)]:
            p.add_patch(Rectangle((.192,y-.009),.264*w,.018,fc=c,lw=0))
        label(p,.528,y,r['seen']+' / '+r['possible'],10,color,True)
        label(p,.667,y,r['pair']+' / '+r['frames'],10,navy,True)
        label(p,.843,y,reasons[r['group']],10,ink)
    label(p,.049,.061,'한 프레임에서 두 물체가 보여도 연속 추적, 위치 일치, 전면 재관측과 안전 검사에서 멈출 수 있다.',11,dim,False,'left')
    save(fig,'pixels')


if __name__=='__main__':
    calibration()
    evidence()
    outcome()
