"""Korean charts derived solely from the verified numeric ledgers."""
import numpy as np
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,chart,teal,red,navy,dim,ink,plt
from phase109_roiscore import OUT,ROI_REPLAY,read,FULL,W,H


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def coverage():
    rows = [r for job in ROI_REPLAY for r in read(OUT/job/'views.csv')
            if r['seed']=='5981002' and r['subset']=='stress' and r['x_mm']==r['y_mm']=='0']
    assert len(rows)==8
    fig,ax = page('같은 통을 바라보는 8개 카메라의 읽기 영역',
        '5981002  ·  통 중앙의 2 × 2 × 4 mm 상자  ·  회색은 512 × 384 전체 화면, 청록색은 실제로 읽은 픽셀')
    for i,r in enumerate(rows):
        x,y = .05+(i%4)*.233,.519-(i//4)*.354
        w,h = .199,.274
        a,b,c,d = [int(r[k]) for k in ('left','top','right','bottom')]
        ax.add_patch(Rectangle((x,y),w,h,fc='#eaf0f5',ec='#b7c8d6',lw=.85))
        ax.add_patch(Rectangle((x+a/W*w,y+(1-d/H)*h),(c-a)/W*w,(d-b)/H*h,
                               fc='#8fd4c7',ec=teal,lw=1.25))
        label(ax,x+.012,y+h-.032,r['angle']+'°',11,ink,True,'left')
        label(ax,x+w/2,y-.033,f"{c-a} × {d-b}   ·   {int(r['pixels'])*800/FULL:.1f}%",11,dim)
    label(ax,.05,.048,'사각형은 센서로 추정한 통의 범위를 투영해 계산했다. 상자의 위치와 크기는 검사 입력에 포함되지 않는다.',11,dim,False,'left')
    finish(fig,'coverage')


def timing():
    data = read(OUT/'by_scene.csv')
    order = sorted(data,key=lambda r:float(r['full_ms']))
    fig,back = page('같은 자세에서 고해상도 검사에 걸린 시간',
          f'기존·신규 {len(data)}자세  ·  각 방식 3회 중앙값  ·  전체 화면이 빠른 자세부터 정렬  ·  단위 ms')
    ax = chart(fig,[.077,.237,.543,.477])
    for method,color in [('full',navy),('roi',teal),('tile','#b96537')]:
        y = np.array([float(x[method+'_ms']) for x in order])
        ax.scatter(np.arange(1,len(y)+1),y,s=20,color=color,lw=0,alpha=.91)
    ax.set(ylim=(0,None),xlim=(0,len(data)+1))
    label(back,.34,.164,'도착 자세 순번',11,dim)
    label(back,.814,.762,'자세별 검사 시간의 중앙값',13,ink,True)
    for j,(method,name,color) in enumerate([('full','전체 화면',navy),('roi','관심 영역 읽기',teal),
                                           ('tile','영역만 렌더링','#b96537')]):
        value = np.median([float(x[method+'_ms']) for x in data])
        y = .655-.182*j
        label(back,.814,y,name,12,color,True)
        label(back,.814,y-.065,f'{value:,.1f} ms',18,color,True)
    label(back,.048,.071,'렌더러를 미리 준비한 뒤 촬영·점군 생성과 안전 판정을 측정했다. 영역만 렌더링한 조건은 정지 상태에서만 비교했다.',11,dim,False,'left')
    finish(fig,'timing')


def outcomes():
    ledger = {(r['part'],r['suite']):r for r in read(OUT/'totals.csv')}
    tasks = next(r for r in read(OUT/'tasks.csv') if r['group']=='new')
    fig,ax = page('장애물 오승인과 빈 통 작업 완료',
        '오승인은 장애물이 있는 배치에서 검사를 통과한 횟수  ·  빈 통에서는 기존 거부를 유지하고 추가 오거부를 집계')
    cols = [.049,.416,.597,.745,.875]
    for i,(x,title) in enumerate(zip(cols,['장애물 시험','배치','추가 검사 전','전체 화면','관심 영역'])):
        label(ax,x,.737,title,12,dim,True,'left' if not i else 'center')
    for i,(part,suite,title) in enumerate([('prior','small','기존 2 mm · 고정 및 미세 이동'),
                    ('new','small','신규 2 mm · 고정 및 미세 이동'),('new','edge','신규 2 mm · 벽 가까이'),
                    ('new','main','신규 · 원래 4개 규격')]):
        y = .646-.096*i
        r = ledger[part,suite]
        ax.axhline(y+.049,xmin=.045,xmax=.947,color='#d4e1eb',lw=.85)
        label(ax,cols[0],y,title,12,ink,True,'left')
        for x,k,c in zip(cols[1:],('n','combined','full','roi'),(dim,red,navy,teal)):
            label(ax,x,y,f"{int(r[k]):,}",14,c,True)
    a = ledger['all','empty']
    ax.add_patch(Rectangle((.043,.089),.907,.189,fc='#eff7f6',ec='none'))
    for x,name,value in [(.202,'빈 통 추가 오거부',str(int(a['n'])-int(a['roi']))+' / '+a['n']),
            (.492,'신규 작업 궤적 일치',tasks['same']+' / '+tasks['n']),
            (.787,'신규 최종 성공 · 양쪽 동일',tasks['recovered']+' / '+tasks['n'])]:
        label(ax,x,.216,name,12,ink,True)
        label(ax,x,.143,value,17,teal,True)
    finish(fig,'outcomes')


if __name__=='__main__':
    coverage()
    timing()
    outcomes()
