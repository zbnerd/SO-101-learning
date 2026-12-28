"""Korean audit figures derived from the archived measurements."""
from collections import Counter
from matplotlib.patches import Rectangle
import numpy as np
from phase109_firstplot import page,label,chart,ink,navy,teal,red,dim,plt
from phase109_eyescore import OUT,EYE,read,both,distance,point


def overview():
    cases=read(OUT/'failures.csv')
    fig,p=page('어깨를 통과할 수 있었던 72장면에서 멈춘 곳',
               '가림판 없이 블록과 통을 모두 무작위 배치   ·   122 mm 방위각 근사로 분류   ·   엄격한 완료 기준')
    label(p,.052,.75,'관측 관련 거부 23건',14,ink,True,'left')
    count=Counter(r['group'] for r in cases)
    for j,(name,n) in enumerate(count.most_common()):
        y=.661-j*.075
        label(p,.055,y,name,11,ink,False,'left')
        p.add_patch(Rectangle((.191,y-.018),.26,.036,color='#e6edf4'))
        p.add_patch(Rectangle((.191,y-.018),n*.052,.036,color=navy if name!='위치 불일치' else teal))
        label(p,.473,y,str(n),12,ink,True)
    label(p,.56,.75,'블록의 실제 노출과 동시 식별',14,ink,True,'left')
    for j,(text,n) in enumerate([('관측·대상 선택 거부',len(cases)),
            ('한 번 이상 블록 윤곽 전체가 보임',sum(int(x['full_frames'])>0 for x in cases)),
            ('두 물체를 한 화면에서 식별',sum(int(x['simultaneous'])>0 for x in cases)),
            ('두 위치 이상에서 동시 식별',sum(int(x['pair_views'])>1 for x in cases))]):
        y=.66-j*.13
        label(p,.56,y,text,11,ink,False,'left')
        p.add_patch(Rectangle((.56,y-.068),.325,.032,color='#e6edf4'))
        p.add_patch(Rectangle((.56,y-.068),.325*n/len(cases),.032,color=teal))
        label(p,.91,y-.054,str(n),12,ink,True)
    label(p,.052,.086,'엄격한 완료 37건   /   관측 관련 거부 23건   /   접근 계획 거부 6건   /   접근 계획 이후 미완료 6건',
          11,dim,False,'left')
    fig.savefig(OUT/'overview.png',dpi=150)
    plt.close(fig)


def anchoring():
    rows=[f for f in read(EYE/'frames.csv') if f['seed']=='6161012']
    base=rows[2]
    passed=[x for x in rows if both(x)]
    assert len(passed)==9
    def delta(f):
        return (point(f)-point(f,True))[:2]
    fig,p=page('6161012  ·  가려진 첫 관측을 기준으로 삼은 결과',
               '왼쪽은 실제 블록 중심에 대한 수평 오차   ·   오른쪽은 제어기가 비교한 3차원 거리   ·   단위 mm')
    ax=chart(fig,[.075,.205,.42,.54])
    ax.set(xlim=(-8.5,3.5),ylim=(-3.3,4.7),xticks=np.arange(-8,4,2),yticks=np.arange(-3,5))
    ax.set_aspect('equal')
    ax.axvline(0,color='#b3c8d7',lw=1)
    ax.axhline(0,color='#b3c8d7',lw=1)
    ax.scatter(*delta(base),color=red,s=120,zorder=4)
    ax.scatter(0,0,color=navy,s=160,marker='*',zorder=4)
    ax.scatter(*np.array([delta(x) for x in passed]).T,color=teal,s=54,zorder=4)
    label(ax,-6.1,3,'초기 관측',11,red,True)
    label(ax,1.05,.68,'정답',11,navy,True)
    label(ax,-2.3,-2.43,'다시 본 3개 시점',11,teal,True)
    label(p,.553,.752,'초기 위치와 다시 본 위치 사이의 거리',13,ink,True,'left')
    for k,f in enumerate(x for x in passed if x['frame']=='82'):
        y=.644-k*.095
        n=distance(base,f)
        label(p,.549,y,f"{float(f['shift']):+.0f} mm",10,dim,False,'left')
        p.add_patch(Rectangle((.638,y-.02),.034*n,.04,color=red))
        label(p,.638+.034*n+.011,y,f'{n:.2f}',11,red,True,'left')
    p.plot([.638+.034*4]*2,[.41,.69],color=navy,ls='--',lw=1.6)
    label(p,.638+.034*4,.375,'허용 4 mm',10,navy,True)
    m=next(x for x in read(OUT/'matches.csv') if x['seed']=='6161012')
    label(p,.549,.27,'세 시점끼리의 최대 차이',12,ink,False,'left')
    label(p,.91,.27,f"{float(m['max_mm']):.2f} mm",14,teal,True,'right')
    label(p,.549,.2,'초기 블록 중심의 수평 오차',12,ink,False,'left')
    label(p,.91,.2,f"{float(base['b_err']):.2f} mm",14,red,True,'right')
    label(p,.052,.075,'다시 본 세 시점은 각 시점 쌍의 첫 번째 카메라다. 이 단계에서 멈춰 반대쪽 카메라와 이후 동작은 검증되지 않았다.',
          11,dim,False,'left')
    fig.savefig(OUT/'anchor.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    overview()
    anchoring()
