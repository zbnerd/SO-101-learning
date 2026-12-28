"""Korean figures. All rates use independent initial placements as the denominator."""
import sys
import numpy as np
from phase109_firstplot import page,chart,label,ink,dim,red,navy,teal,plt,FontProperties,FONT
from phase110_explore import OUT,read

def legend(ax,**kw):
    ax.legend(frameon=False,prop=FontProperties(fname=FONT+'Regular.ttc',size=10.5),**kw)


def real():
    rows=read(OUT/'rgb_horizon.csv')
    fig,b=page('영상이 1초 앞의 관절 명령 예측에 도움이 됐나',
               '같은 지시로 따로 남긴 18개 실물 시연   ·   770개 구간   ·   6축 평균절대오차가 작을수록 정확함')
    ax=chart(fig,[.066,.254,.455,.49])
    for name,title,color in [('hold','현재 자세 유지','#879bad'),('rgb_swapped','다른 장면 영상',red),
                              ('state','관절 이력',navy),('rgb','관절 + 두 영상',teal)]:
        group=[r for r in rows if r['group']=='held' and r['method']==name and float(r['size'])!=.25]
        ax.plot(np.arange(1,31)/30,[float(r['mae']) for r in group],color=color,label=title,lw=2.6)
    legend(ax,loc='upper left')
    ax.set(xlim=(0,1),ylim=(0,14),xticks=[0,.2,.4,.6,.8,1])
    label(b,.067,.778,'생성할 명령까지의 시간과 오차',13,ink,True,'left')
    label(b,.295,.169,'미래 시점 (초)',11,dim)
    label(b,.57,.778,'같은 시연에서 영상 시각만 바꾸면',13,ink,True,'left')
    ab=read(OUT/'rgb_pair_effect.csv')
    for j,(name,value,color) in enumerate(zip(('두 영상 동기화','상단 시각 변경','손목 시각 변경','두 시각 모두 변경'),
           [float(ab[0]['after'])]+[float(r['before']) for r in ab[1:]],(teal,navy,navy,navy))):
        y=.694-.12*j
        label(b,.57,y,name,11.5,dim,False,'left')
        b.barh(y,value*.032,.047,left=.715,color=color,align='center')
        label(b,.948,y,f'{value:.3f}',12,color,True,'right')
    label(b,.57,.197,'같은 모델에 시연 길이의 절반만큼 시차를 줬다.',10.6,dim,False,'left')
    label(b,.046,.064,'오차는 데이터셋 고유 단위다. 실물에서 물체를 운반하거나 안착시킬 수 있는지는 이 그림으로 판단할 수 없다.',11,dim,False,'left')
    fig.savefig(OUT/'horizon.png',dpi=140)
    plt.close(fig)

    fig,b=page('훈련과 검증의 차이, 작업 지시가 바뀐 뒤의 오차',
            '훈련 시연 231개   ·   두 번의 초기화   ·   오른쪽은 모델 선택에서 제외한 시연별 비교')
    log=read(OUT/'rgb_learning.csv')
    scores=read(OUT/'rgb_episodes.csv')
    ax=chart(fig,[.067,.24,.398,.49])
    label(b,.067,.764,'시드 두 개의 평균 학습 곡선',13,ink,True,'left')
    for key,name,color in [('state','관절',navy),('rgb','관절 + 영상',teal)]:
        for column,tag,style in [('train_mae','훈련','-'),('val_mae','검증','--')]:
            y=[np.mean([float(r[column]) for r in log if r['size']=='1.0' and r['method']==key and int(r['epoch'])==k])
               for k in range(1,13)]
            ax.plot(np.arange(1,13),y,color=color,ls=style,lw=2.3,label=name+' · '+tag)
    ax.set(xlim=(1,12),xticks=[1,3,6,9,12])
    legend(ax,loc='upper right')
    label(b,.263,.155,'반복 학습 횟수 (epoch)',11,dim)
    label(b,.542,.764,'관절만 쓸 때의 오차에서 영상 모델의 오차를 뺀 값',12,ink,True,'left')
    ax=chart(fig,[.542,.24,.408,.49])
    a={v['episode']:float(v['mae']) for v in scores if v['size']=='1.0' and v['group']=='held' and v['method']=='state'}
    delta=[a[v['episode']]-float(v['mae']) for v in scores if v['size']=='1.0' and v['group']=='held' and v['method']=='rgb']
    shift=[float(v['state'])-float(v['rgb']) for v in read(OUT/'transfer_episodes.csv')]
    for ds,loc in ((delta,0),(shift,20)):
        ax.bar(np.arange(len(ds))+loc,sorted(ds),color=[teal if v>=0 else red for v in sorted(ds)],width=.82)
    ax.set_xticks([])
    ax.axhline(0,color=ink,lw=1)
    label(b,.64,.167,'같은 지시 18개',11,ink)
    label(b,.837,.167,'다른 지시 21개',11,ink)
    label(b,.047,.06,'초록은 영상으로 오차가 줄어든 시연, 주황은 오차가 늘어난 시연이다. 다른 지시에서는 물체와 작업 조건도 함께 바뀌었다.',11,dim,False,'left')
    fig.savefig(OUT/'generalization.png',dpi=140)
    plt.close(fig)


def simulation():
    rows=read(OUT/'paired.csv')
    fig,b=page('두 위치를 모두 바꾼 30장면의 Strict 완료',
               '같은 초기 상태의 완료와 중단을 비교했다. 마지막 세 방식은 두 회전 후보가 있을 때만 적용했다.')
    ar=[('legacy','기존 제어기'),('rule','형상 확장 + 기존 각도'),('alternate','두 번째 각도'),
        ('mlp','신경망 후보 선택'),('generated','재관측 각도 생성')]
    for k,g in enumerate(('round_bin','square_bin')):
        cases=[r for r in rows if r['shape']==g]
        x=.253+.348*k
        label(b,x+.156,.769,'원형 통' if not k else '사각 통',13,ink,True)
        for i,r in enumerate(cases):
            label(b,x+i*.0225,.709,str(int(r['seed'])%100),8.5,dim)
            for j,(method,_) in enumerate(ar):
                y=.65-.076*j
                ok=int(r[method+'_recovered'])
                b.barh(y,.019,.06,left=x+i*.0225-.0095,color=teal if ok else '#e4ebf0')
                if int(r['paired']) and j>=1:
                    label(b,x+i*.0225,y,'•',11,'white' if ok else ink,True)
    for j,(method,title) in enumerate(ar):
        y=.65-.076*j
        label(b,.22,y,title,11,ink,False,'right')
        n=sum(int(r[method+'_recovered']) for r in rows)
        label(b,.964,y,f'{n}/30',11,ink,True,'right')
    label(b,.046,.21,'초록은 안착과 HOME 복귀까지 완료한 장면, 회색은 미출발을 포함한 실패다. 점은 두 각도 후보가 있었음을 표시한다.',11,dim,False,'left')
    label(b,.046,.123,'열 번호는 최초 배치 순번이다. 다시 뽑은 시드와 실제 실행·공유 여부는 장면별 대응표에서 확인할 수 있다.',11,dim,False,'left')
    fig.savefig(OUT/'tasks.png',dpi=140)
    plt.close(fig)

def comparison():
    data = {r['method']:r for r in read(OUT/'comparison.csv') if r['group']=='both'}
    fig,b=page('큐브와 통을 모두 무작위로 배치한 30장면',
               '일반 완료는 안착과 HOME 복귀까지, Strict 완료는 파지와 운반 중 품질 조건까지 요구한다.')
    label(b,.335,.762,'일반 완료',12,navy,True,'left')
    label(b,.70,.762,'Strict 완료',12,teal,True,'left')
    keys=[('legacy','기존 10.9 제어기'),('rule','사각 통 지원 + 기존 각도'),
          ('mlp','두 각도 중 신경망이 선택'),('generated','신경망 점수로 재관측 각도 생성'),
          ('direct_state','실물 관절 모델의 1초 명령'),('direct_rgb','실물 영상 모델의 1초 명령')]
    for i,(key,name) in enumerate(keys):
        row=data[key]
        y=.674-i*.093
        label(b,.299,y,name,11.5,ink,True,'right')
        for x,col,k in [(.335,navy,'complete'),(.700,teal,'strict')]:
            n=int(row[k])
            b.barh(y,.165,.044,left=x,color='#edf3f6')
            b.barh(y,.165*n/10,.044,left=x,color=col)
            label(b,x+.178,y,f'{n}/30',12,col if n else red,True,'left')
    label(b,.046,.098,'막대 전체 길이는 완료 10건이다. 모든 방식에 미출발을 포함했다. 아래 두 모델은 운동 한계로 출발하지 못했다.',11,dim,False,'left')
    label(b,.046,.042,'상단 네 방식은 같은 제어기를 사용한다. 재관측 각도 생성 외에 사각 통 처리도 바뀌므로 두 효과를 분리해 읽어야 한다.',10.5,dim,False,'left')
    fig.savefig(OUT/'comparison.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    {'real':real, 'sim':simulation, 'comparison':comparison}[sys.argv[1]]()
