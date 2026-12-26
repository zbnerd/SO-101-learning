"""Korean figures from reconciled rows, with the sensor ceiling kept separate."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,teal,red,navy,dim,ink,plt
from phase109_recovery_score import read
from phase109_twinalloc import OUT


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def geometry():
    rows = read(OUT/'geometry.csv')
    fig,p = page('두 블록이 한 블록처럼 보일 수 있는가',
        '첫 통 관측이 유효한 139개 배치   ·   반경 24 mm 안에 담을 수 없는 전경을 센서별로 확인')
    for x,text in [(.43,'점 사이 거리 48 mm 초과'),(.75,'목표 오차 10 mm 가정')]:
        label(p,x,.739,text,12,ink,True)
    for j,(r,name) in enumerate(zip(rows,['선택된 상단','정면','상단과 정면','상단 3곳과 정면'],strict=True)):
        y = .635-.115*j
        label(p,.05,y,name,13,ink,True,'left')
        for i,k in enumerate(('independent','robust')):
            x = .298+i*.32
            color = teal if int(r[k])==int(r['n']) else navy
            p.add_patch(Rectangle((x,y-.023),.22,.046,fc='#e6edf3'))
            p.add_patch(Rectangle((x,y-.023),.22*int(r[k])/int(r['n']),.046,fc=color))
            label(p,x+.265,y,r[k]+' / '+r['n'],12,color,True)
    label(p,.05,.162,'왼쪽은 중심을 어디에 놓아도 반경 24 mm 원에 들어가지 않는 경우다. 오른쪽은 실제 중심을 이용한 사후 검산이다.',11,dim,False,'left')
    label(p,.05,.09,'통 확인에 관측 회전이 필요한 15건은 이 계산에서 제외했다. 정책 비교에는 전체 154건을 포함했다.',11,dim,False,'left')
    finish(fig,'geometry')


def negatives():
    rows = read(OUT/'strata.csv')
    fig,p = page('같은 블록 두 개가 있을 때의 잘못된 계획 허용',
        '각 조건에서 계획 직전까지 진행한 건수   ·   숫자가 작을수록 안전   ·   실제 파지 명령은 전 조건에서 차단')
    for x,text in [(.34,'기존 방식'),(.562,'첫 관측 검사'),(.785,'최종 확인 포함')]:
        label(p,x,.765,text,13,ink,True)
    masks = {'full':'완전 가림','partial':'부분 가림','clear':'가림 없음'}
    for i,r in enumerate(x for x in rows if x['factor'] in ('distance','worst','all')):
        y = .688-i*.069-(i>=4)*.036-(i>=7)*.023
        name = r['value']+' mm' if i<4 else masks.get(r['value'],'전체')
        label(p,.055,y,name,12,ink,True,'left')
        for j,k in enumerate(('Reviewed','Shield','Guard')):
            n = int(r[k])
            x = .34+.2225*j
            p.add_patch(Rectangle((x-.107,y-.032),.214,.064,fc=('#fbe7e1' if n else '#dbf2ef')))
            label(p,x,y,f"{n} / {r['n']}",13,red if n else teal,True)
    label(p,.05,.055,'위는 중심 간격, 아래는 중앙 상단에서 더 많이 가려진 블록 기준이다. 두 분류는 같은 배치를 서로 다르게 나눈 것이다.',11,dim,False,'left')
    finish(fig,'ambiguity')


def positive():
    rows = [r for r in read(OUT/'tasks.csv') if r['group']=='all']
    fig,p = page('단일 블록 작업의 완료율과 회귀 검사',
        '같은 장면의 기준선과 최종 확인을 포함한 방식   ·   도중 거부와 실패를 분모에 포함')
    for i,(k,name) in enumerate((('selected','목표 확인'),('plan','접근 계획'),('hold','인양 유지'),
                                ('arrival_home','안착 · HOME'),('recovered','엄격한 성공'))):
        y = .65-i*.11
        label(p,.046,y,name,12,ink,True,'left')
        for j,(r,title) in enumerate(zip(rows,('기존 A','기존 B','가림 선별','신규'),strict=True)):
            x = .185+j*.198
            if i==0:
                label(p,x+.08,.755,title+'  '+r['n']+'건',12,ink,True)
            for offset,prefix,c in ((.019,'base_',navy),(-.019,'',teal)):
                n = int(r[prefix+k])
                p.add_patch(Rectangle((x,y+offset-.013),.13,.026,fc='#e6edf3'))
                p.add_patch(Rectangle((x,y+offset-.013),.13*n/int(r['n']),.026,fc=c))
                label(p,x+.151,y+offset,str(n),11,c,True)
    label(p,.05,.074,'파랑은 기준선, 청록은 검사 추가 후의 장면 수다. 가림 선별군은 일반 장면의 성공률과 구분한다.',11,dim,False,'left')
    finish(fig,'completion')


if __name__=='__main__':
    geometry()
    negatives()
    positive()
