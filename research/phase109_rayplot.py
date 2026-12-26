"""Regenerate the figures from numeric ledgers only."""
from collections import defaultdict
import numpy as np
from matplotlib.patches import Rectangle
from phase109_firstplot import page,chart,label,plt,ink,dim,navy,teal,red
from phase109_rayalloc import OUT,read


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def pixels():
    key = lambda x:(int(x['seed']),int(x['x_mm']),int(x['y_mm']))
    missed = sorted((r for r in read(OUT/'misses.csv') if r['part']=='prior'),key=key)
    points = defaultdict(list)
    for job in ('raya','rayb','rayc'):
        for p in read(OUT/job/'rays.csv'):
            points[key(p),p['level']].append(float(p['sensed_mm']))
    assert len(missed)==19
    fig,back = page('기존 오승인 19건에서 장애물 표면을 본 픽셀',
        '점 하나는 깊이가 변한 픽셀 한 개   ·   가로축은 장면 번호와 X·Y 좌표 순   ·   세로축은 추정 바닥 위 높이 (mm)')
    for j,(lev,title) in enumerate([('lo','기존 256 × 192'),('hi','추가 512 × 384')]):
        x = .061+.492*j
        label(back,x+.199,.752,title,15,ink,True)
        ax = chart(fig,[x,.266,.392,.421])
        ax.axhspan(3,4.65,color='#e4f5ef',zorder=0)
        ax.axhline(3,color=red,lw=1.45,ls='--')
        ax.set(xticks=list(range(1,20,2)),yticks=[0,1,2,3,4],xlim=(.3,19.7),ylim=(-.4,4.65))
        for i,r in enumerate(missed,1):
            y = np.asarray(points[key(r),lev])
            assert len(y)==int(r[lev+'_visible'])
            dx = .31*np.sin(np.arange(len(y))*2.4)
            ax.scatter(i+dx,y,c=[teal if v>3 else navy for v in y],
                       s=14 if j else 24,lw=0,alpha=.76)
        count = sum(int(r[lev+'_used'])>=2 for r in missed)
        label(back,x+.199,.176,f'돌출점 2개 이상인 배치   {count} / 19',13,teal if j else red,True)
    label(back,.046,.078,'기본 5시점은 고정하고 경사 8시점의 해상도를 바꿨다. 점선은 바닥 위 3 mm이며, 표본 수는 하강 명령 없이 측정했다.',11,dim,False,'left')
    finish(fig,'pixels')


def outcomes():
    totals = {(r['part'],r['suite']):r for r in read(OUT/'totals.csv')}
    fig,ax = page('작은 장애물을 놓치고 승인한 횟수',
                  '기존 8방향 검사를 통과한 경우에만 같은 해상도 또는 고해상도로 한 번 더 확인')
    cols = [.048,.393,.547,.711,.875]
    for i,(x,s) in enumerate(zip(cols,['장애물 배치','배치 수','기존 검사','같은 해상도 재촬영','고해상도 추가'])):
        label(ax,x,.739,s,12,dim,True,'left' if not i else 'center')
    for i,(part,suite,name) in enumerate([('prior','stress','기존 자세  ·  2 × 2 × 4 mm'),
        ('new','stress','신규 자세  ·  2 × 2 × 4 mm'),('new','jitter','신규 자세  ·  위치 미세 이동'),
        ('new','main','신규 자세  ·  기존 4개 규격')]):
        r = totals[part,suite]
        y = .618-i*.129
        if i<2:
            ax.add_patch(Rectangle((.04,y-.063),.91,.126,fc='#eff5f8',ec='none'))
        ax.axhline(y+.065,xmin=.04,xmax=.95,lw=.9,color='#d4e1eb')
        label(ax,.048,y,name,13,ink,True,'left')
        for x,k,c in zip(cols[1:],('n','combined','repeat','fine'),(ink,red,navy,teal)):
            label(ax,x,y,f"{int(r[k]):,}",15,c,True)
    label(ax,.048,.107,'위치 미세 이동은 새 장면에서 기본 14개 위치를 X·Y축별로 최대 2 mm 이동한 별도 시험이다.',11,dim,False,'left')
    label(ax,.048,.055,'같은 도착 자세를 반복 사용했다. 배치당 오승인율을 실제 로봇의 충돌률로 해석할 수 없다.',11,dim,False,'left')
    finish(fig,'outcomes')


def tasks():
    data = {r['group']:r for r in read(OUT/'tasks.csv')}
    timing = {(r['part'],r['field']):r for r in read(OUT/'timing.csv')}
    fig,ax = page('신규 빈 통 작업과 검사 시간',
        '안착과 HOME은 마지막 60프레임의 안착 및 15프레임의 복귀로 판정   ·   최종 성공은 파지·운반 조건까지 적용')
    cols = [.05,.29,.432,.57]
    for i,(x,s) in enumerate(zip(cols,['신규 장면','안착·복귀','기존 성공','변경 후 성공'])):
        label(ax,x,.705,s,13,dim,True,'left' if not i else 'center')
    for j,(k,s) in enumerate([('random','무작위'),('positive','+Y 선별'),('new','신규 전체')]):
        r = data[k]
        y = .583-.145*j
        ax.axhline(y+.072,xmin=.05,xmax=.635,lw=.9,color='#d4e1eb')
        label(ax,.05,y,s,14,ink,True,'left')
        for x,a,c in zip(cols[1:],['arrival_home','base_recovered','recovered'],[ink,navy,teal]):
            label(ax,x,y,r[a]+' / '+r['n'],15,c,True)
    label(ax,.815,.719,'추가 촬영과 검사 중앙값',13,ink,True)
    for i,(key,name) in enumerate([('repeat_ms','같은 해상도'),('fine_ms','고해상도')]):
        r = timing['all',key]
        y = .597-i*.222
        label(ax,.815,y,name,12,dim)
        label(ax,.815,y-.078,f"{float(r['median']):.1f} ms",20,teal,True)
    n = timing['all','fine_ms']['n']
    label(ax,.05,.105,f'시간은 기존·신규 도착 자세 {n}건에서 렌더러를 준비한 뒤 측정했다. 추가 검사 중에는 모의 물리 시간이 흐르지 않는다.',11,dim,False,'left')
    finish(fig,'work')


if __name__=='__main__':
    pixels()
    outcomes()
    tasks()
