"""Paired task counts and camera geometry derived only from the saved numerical results."""
from matplotlib.patches import Rectangle
import numpy as np
from phase109_firstplot import page,label,teal,red,navy,dim,ink,plt
from phase109_glimpsealloc import OUT,read


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def visibility():
    data = read(OUT/'pairs.csv')
    home = read(OUT/'grid.csv')
    diag = [r for r in read(OUT/'diagnosis.csv') if r['stop'].startswith('target_')]
    fig,p = page('가림을 해소할 수 있는 관측 자세',
                 '블록과 통 윤곽을 두 카메라에서 동시에 확인한 위치 쌍의 수  ·  정지 시 9쌍, 각 회전 요청마다 7쌍')
    goals = ['HOME','−1.4 rad','+1.4 rad','−0.7 rad','+0.7 rad']
    label(p,.055,.757,'장면',12,ink,True,'left')
    label(p,.184,.757,'블록 가림',12,ink,True)
    for i,title in enumerate(goals):
        label(p,.348+.129*i,.757,title,12,ink,True)
    for i,r in enumerate(diag):
        y = .676-.092*i
        label(p,.055,y,r['seed'],12,ink,True,'left')
        label(p,.184,y,f"{100*(1-int(r['visible'])/int(r['total'])):.0f}%",12,dim)
        for j,g in enumerate((None,-1.4,1.4,-.7,.7)):
            records = [x for x in (home if g is None else data)
                       if x['seed']==r['seed'] and (g is None or float(x['goal'])==g)]
            n = len({x['center'] for x in records if x['pair']=='1'})
            valid = g is None or records[0]['gate']=='clear'
            x = .348+.129*j
            c = ('#f9e6e1' if not valid else '#e9eff4' if not n else
                 '#ccefe7' if n<4 else '#77ccba')
            p.add_patch(Rectangle((x-.061,y-.041),.122,.082,fc=c))
            label(p,x,y,str(n) if valid else '회전 거부',12,ink if valid else red,True)
    label(p,.055,.122,'각도는 요청값이다. 기존 관측기가 안전 검사와 가시성 점수로 실제 회전 위치를 선택했다.',11,dim,False,'left')
    label(p,.055,.062,'숫자는 깊이 영상으로 확인한 기하 조건이다. 물체 분류, 파지와 안착 성공은 별도로 평가했다.',11,dim,False,'left')
    finish(fig,'angles')


def outcome():
    table = [r for r in read(OUT/'tasks.csv') if r['group']=='all']
    fig,p = page('목표 블록 확인부터 안착과 HOME 복귀까지',
                 '파란색은 기준선, 청록색은 관측 보완 후의 장면 수  ·  각 집단에서 도중에 멈춘 장면을 분모에 포함')
    for j,(rec,title) in enumerate(zip(table,('기존 24장면','신규 24장면','추가 가림 8장면'),strict=True)):
        x = .232+.248*j
        label(p,x+.107,.752,title,13,ink,True)
        for i,(k,h) in enumerate([('selected','블록 확인'),('plan','접근 계획'),('hold','인양 유지'),
                                  ('arrival_home','안착 · HOME'),('recovered','엄격한 성공')]):
            y = .658-i*.116
            if not j:
                label(p,.053,y,h,12,ink,True,'left')
            for offset,pre,c in ((.02,'base_',navy),(-.02,'',teal)):
                n = int(rec[pre+k])
                p.add_patch(Rectangle((x,y+offset-.013),.166,.026,fc='#e6edf3'))
                p.add_patch(Rectangle((x,y+offset-.013),.166*n/int(rec['n']),.026,fc=c))
                label(p,x+.191,y+offset,str(n),11,c,True)
    label(p,.05,.076,'추가 가림 장면은 관측 조건으로 선별했다. 이 집단의 성공률은 일반 장면의 성공률과 따로 해석한다.',11,dim,False,'left')
    finish(fig,'results')


def clearance():
    from phase109_firstgate import gap_mm
    from phase109_firstplot import chart
    from phase109_glimpsealloc import ROI
    rows = [r for r in read(OUT/'diagnosis.csv') if r['cause']=='carry_shoulder']
    data = read(ROI/'roinew/sensing.csv')
    fig,p = page('세 장면에서 모든 운반 후보가 지나야 하는 어깨 각도',
                 '각 장면의 36개 후보가 공유하는 각도 구간  ·  관측한 통 위치와 안전 여유를 반영한 가장 큰 간격  ·  단위 mm')
    for i,row in enumerate(rows):
        x = .068+.317*i
        ax = chart(fig,[x,.282,.253,.419])
        label(p,x+.126,.768,row['seed'],13,ink,True)
        theta = np.linspace(float(row['left']),float(row['right']),1001)
        records = [a for a in data if a['kind']=='sweep' and row['seed'] in a['original']]
        gap = np.max([gap_mm([float(a['center_x']),float(a['center_y'])],theta,
                             float(a['radius_mm'])+float(a['pad_mm'])) for a in records],axis=0)
        ax.set(xlim=(theta.min(),theta.max()),ylim=(-12,42))
        ax.axhline(0,lw=.9,color=ink)
        ax.fill_between(theta,gap,0,where=gap<=0,color='#eabbb4')
        ax.plot(theta,gap,color=navy,lw=2)
        ax.scatter(theta[gap.argmin()],gap.min(),s=36,color=red,zorder=4)
        label(p,x+.126,.191,f"{theta[gap.argmin()]:+.3f} rad    ·    {gap.min():.2f} mm",12,red,True)
    label(p,.05,.076,'가로축은 1번 관절의 각도다. 빨간 점에서는 36개 후보 모두 통의 안전 영역과 겹친다.',11,dim,False,'left')
    finish(fig,'shoulder')


if __name__=='__main__':
    visibility()
    clearance()
    outcome()
