"""Figures for the same 60 development scenes. Read only verified summary tables."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,ink,navy,red,teal,dim,plt
from phase109_pairset import OUT,read

GROUPS={'home':'HOME 배치 불가','blind':'사각지대 출발 거부','plan':'접근 계획 거부',
        'observation':'그 밖의 관측·재관측','late':'파지 기준·후퇴 시야','success':'기존 성공'}
METHODS={'original':('10.2 원래 FSM','#777f90'),'current':('10.9 현재 방식',navy),
         'oracle':('10.9 정답 인식',teal)}


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def stages():
    data=read(OUT/'totals.csv')
    fig,p=page('같은 60장면에서 어디까지 갔나',
        '블록과 통 위치를 모두 무작위로 배치한 개발 장면  ·  가림판 없음  ·  각 막대는 전체 60건 중 해당 단계에 도달한 수')
    for i,m in enumerate(METHODS):
        name,color=METHODS[m]
        label(p,.316+i*.26,.761,name,14,color,True)
    for i,(key,title) in enumerate([('selected','대상 선택'),('plan','접근 계획 승인'),('hold','파지 유지'),
          ('transfer','통 위 도착'),('lower','하강'),('arrival_home','안착과 HOME'),('recovered','엄격한 완료')]):
        y=.684-i*.084
        if i==6:
            p.add_patch(Rectangle((.032,y-.04),.936,.08,color='#e0f4ee'))
        label(p,.046,y,title,12,ink,True,'left')
        for j,r in enumerate(data):
            x=.221+j*.26
            c=METHODS[r['policy']][1]
            n=int(r[key])
            for w,clr in [(1,'#e8edf2' if i!=6 else 'white'),(n/60,c)]:
                p.add_patch(Rectangle((x,y-.013),.162*w,.026,color=clr,lw=0))
            label(p,x+.202,y,str(n),13,c,True,'right')
    label(p,.046,.069,'엄격한 완료에는 안착 60프레임, HOME 15프레임 외에도 파지 품질과 안전 판정, 작업 확인이 필요하다.',11,dim,False,'left')
    finish(fig,'stages')


def transitions():
    rows=read(OUT/'paired.csv')
    fig,p=page('정답 인식이 어떤 장면의 결과를 바꿨나',
        '현재 방식의 최초 종료 사유로 묶었다. 각 칸은 한 장면이며 같은 행에서는 시드가 작은 순서다.')
    tones={(1,1):(navy,'성공 유지'),(0,1):(teal,'새로 성공'),(1,0):(red,'성공 상실'),(0,0):('#e3e9ef','둘 다 미완료')}
    for i,((a,b),(c,s)) in enumerate(tones.items()):
        x=.05+i*.224
        n=sum((int(r['current_recovered']),int(r['oracle_recovered']))==(a,b) for r in rows)
        p.add_patch(Rectangle((x,.748),.018,.033,color=c))
        label(p,x+.028,.765,s+f'  {n}건',12,ink,True,'left')
    for i,(k,title) in enumerate(GROUPS.items()):
        part=[r for r in rows if r['category']==k]
        y=.644-.091*i
        label(p,.046,y,title,12,ink,True,'left')
        for j,r in enumerate(part):
            c=tones[int(r['current_recovered']),int(r['oracle_recovered'])][0]
            p.add_patch(Rectangle((.255+.036*j,y-.027),.03,.054,color=c,lw=0))
        n=sum(int(r['oracle_recovered']) for r in part)
        label(p,.948,y,f'{n} / {len(part)}',13,teal if n else dim,True,'right')
    label(p,.046,.072,'오른쪽 수치는 정답 인식으로 엄격하게 완료한 장면 수다. 정답에는 카메라에서 가려진 물체의 정보도 포함된다.',11,dim,False,'left')
    finish(fig,'changes')


if __name__=='__main__':
    stages()
    transitions()
