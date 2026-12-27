"""Regenerate Korean counts and timings from the reconciled ledgers."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,ink,navy,red,teal,dim,plt
from phase109_spanalloc import OUT
from phase109_recovery_score import read


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def time_plot():
    table = read(OUT/'time.csv')
    row = table[0]
    fig,p = page('두 블록 154건에서 관측을 멈추기까지',
        '파랑은 기존 최종 검사, 청록은 48 mm 조기 거부 추가   ·   양쪽 모두 파지 계획 오승인 0건')
    for j,(key,title,unit,fmt) in enumerate([
        ('look','관측 회전','회',',.0f'),('steps','회전에 쓴 모의 시간','초',',.1f'),
        ('packets','카메라 입력','쌍',',.0f'),('p50_ms','정지까지 경과 시간 중앙값','ms',',.0f'),
        ('p95_ms','정지까지 경과 시간 95백분위','ms',',.0f')]):
        y = .72-j*.116
        label(p,.05,y,title,12,ink,True,'left')
        base = float(row['base_'+key])
        for offset,prefix,color in ((.021,'base_',navy),(-.021,'',teal)):
            n = float(row[prefix+key])
            p.add_patch(Rectangle((.36,y+offset-.015),.395,.03,fc='#e8eff4'))
            p.add_patch(Rectangle((.36,y+offset-.015),.395*n/base,.03,fc=color))
            amount = n/600 if key=='steps' else n
            label(p,.783,y+offset,format(amount,fmt)+' '+unit,12,color,True,'left')
    label(p,.05,.11,'각 행의 막대 길이는 기존 값을 기준으로 표시했다. 11.7초는 13번의 회전에 해당하는 모의 시간 합계다.',11,dim,False,'left')
    label(p,.05,.055,'하단 두 행은 CPU 환경에서 잰 실제 경과 시간이다. 두 정책의 실행 순서를 77개 배치씩 서로 바꿨다.',11,dim,False,'left')
    finish(fig,'time')


def obscured():
    data = read(OUT/'conditions.csv')
    fig,p = page('기준 영상에 가림판이 포함되면 무엇이 달라지는가',
                 '12개 배치에 같은 가림 조건을 적용했다. 오른쪽 세 열은 파지 계획 직전까지 잘못 진행한 건수다.')
    for j,name in enumerate(['가림판 조건','동시 가림','48 mm 초과','기존 검사','조기 거부','기준 영상 확인']):
        label(p,[.149,.346,.48,.61,.74,.882][j],.745,name,12,ink,True)
    for i,(r,name) in enumerate(zip(data,['없음','고정 10 mm','고정 20 mm','고정 30 mm','새로 등장 30 mm'],strict=True)):
        y = .65-i*.104
        label(p,.05,y,name,12,ink,True,'left')
        for j,k in enumerate(('both_hidden','wide','Guard','Span','Protected')):
            x = [.346,.48,.61,.74,.882][j]
            count = int(r[k])
            bg,fg = ('#edf3f8',navy) if j<2 else (('#f9e4de',red) if count else ('#dbf2ed',teal))
            p.add_patch(Rectangle((x-.061,y-.047),.122,.094,fc=bg))
            label(p,x,y,str(count)+' / 12',12,fg,True)
    label(p,.05,.115,'동시 가림은 원래 블록이 상단과 정면에서 모두 사라진 경우다. 새로 등장한 가림판은 빈 작업대 영상에 없다.',11,dim,False,'left')
    label(p,.05,.057,'기준 영상 확인은 카메라 앞이 막혔을 때 일괄 정지하는 추가 대조다. 두 블록을 식별하는 기능은 검증하지 않았다.',11,dim,False,'left')
    finish(fig,'conditions')


def tasks():
    data = [r for r in read(OUT/'tasks.csv') if r['group']=='all' and r['job']!='all']
    fig,p = page('단일 블록 작업에서 기존 성공 유지 여부',
             '기존 검사 → 조기 거부 추가   ·   거부와 실패도 포함한 장면 수   ·   안착과 HOME은 마지막 60프레임 안착과 15프레임 복귀 확인')
    for j,title in enumerate(['장면군','전체','검사 실행','안착 · HOME','엄격한 성공','같은 궤적']):
        label(p,[.14,.30,.425,.582,.75,.90][j],.75,title,12,ink,True)
    for i,(r,name) in enumerate(zip(data,['기존 A','기존 B','기존 C','가림 선별','신규'],strict=True)):
        y = .653-i*.106
        p.add_patch(Rectangle((.04,y-.048),.92,.096,fc='#eef4f8' if i<4 else '#dcf3ef'))
        label(p,.14,y,name,13,ink,True)
        for x,key in ((.30,'n'),(.425,'checked'),(.90,'same')):
            label(p,x,y,r[key],13,navy,True)
        for x,key in ((.582,'arrival_home'),(.75,'recovered')):
            label(p,x,y,r['base_'+key]+' → '+r[key],13,teal,True)
    label(p,.05,.111,'검사 실행은 어깨 검사를 통과하고 처음 정지한 자세에서 통이 확인되어 전경 지름을 계산한 횟수다.',11,dim,False,'left')
    label(p,.05,.055,'통을 확인할 수 없으면 기존 절차를 유지한다. 엄격한 성공에는 파지 중 2 mm 이동 제한도 포함된다.',11,dim,False,'left')
    finish(fig,'completion')


if __name__=='__main__':
    time_plot()
    obscured()
    tasks()
