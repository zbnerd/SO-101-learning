"""Draw the comparison directly from the reconciled diagnostic ledgers."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,ink,navy,red,teal,dim,plt
from phase109_crossalloc import OUT
from phase109_recovery_score import read


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def views():
    lookup = {x['view']:x for x in read(OUT/'views.csv') if x['group']=='all'}
    fig,p = page('어느 방향에서 팔 뒤의 빈 공간을 확인할 수 있었나',
                 '단일 블록 128건 중 로컬 정지 관측과 배치 조건을 통과한 100건   ·   상단과 정면을 유지하고 추가 카메라 방향만 변경')
    for x,t in ((.145,'추가 시점'),(.535,'두 번째 블록이 있을 가능성을 배제한 건수'),(.863,'팔을 지운 대조')):
        label(p,x,.755,t,12,ink,True)
    for i,key in enumerate(['base','a45','a90','a135','a180','a225','a270','a315','both']):
        r = lookup[key]
        title = {'base':'없음','both':'270° + 90°'}.get(key,key[1:]+'°')
        n = int(r['continued'])
        y = .695-.06*i
        c = teal if key in ('a270','both') else navy
        label(p,.144,y,title,12,c,True)
        p.add_patch(Rectangle((.264,y-.016),.432,.032,fc='#e6eef3'))
        p.add_patch(Rectangle((.264,y-.016),.432*n/int(r['eligible']),.032,fc=c))
        label(p,.737,y,str(n),12,c,True)
        label(p,.86,y,r['hide_robot'] or '—',12,dim,True)
    label(p,.05,.112,'오른쪽 열은 추가 카메라에만 로봇을 그리지 않은 원인 분석이다. 대시는 미실행을 뜻한다.',11,dim,False,'left')
    label(p,.05,.053,'로컬에서는 270°로 97건에 충분했고 3건에 90°가 필요했다. 전체 작업에서는 1건이 수치 경계에서 추가로 거부됐다.',11,dim,False,'left')
    finish(fig,'views')


def negative():
    rows = read(OUT/'negative.csv')
    fig,p = page('블록이 두 개인데도 파지 계획까지 진행한 횟수',
           '세 방식 모두 파지 명령을 내리기 전에 중단했다. 정면 가림을 감지하면 일괄 정지하거나 측면에서 숨을 공간을 검사했다.')
    for j,(k,t) in enumerate((('previous','기존 가림 조건'),('more','신규 배치'))):
        data = [r for r in rows if r['cohort']==k]
        x = .05+.475*j
        label(p,x,.725,f'{t}   ·   {len(data)}건',15,ink,True,'left')
        for i,(field,title) in enumerate((('Span','기존 검사'),('Lock','일괄 정지'),('Cross','측면 검사'))):
            y = .623-i*.122
            n = sum(int(r[field]) for r in data)
            c = red if n else teal
            label(p,x,y,title,12,navy,True,'left')
            p.add_patch(Rectangle((x+.119,y-.022),.20,.044,fc='#eaf0f5'))
            p.add_patch(Rectangle((x+.119,y-.022),.20*n/15,.044,fc=c))
            label(p,x+.332,y,f'{n} / {len(data)}',13,c,True,'left')
        stops = sum(r['Cross_stop']=='unseen_space' for r in data)
        label(p,x,.255,f'{len(data)-stops}건은 선행 검사에서, {stops}건은 측면 검사에서 정지',11,ink,True,'left')
    label(p,.05,.125,'기존 오승인에서는 원래 블록이, 신규 오승인에서는 추가 블록이 상단과 정면에 모두 보이지 않았다.',11,dim,False,'left')
    label(p,.05,.064,'같은 시드에서 가림판이나 블록 위치를 바꾼 반복 조건을 포함한다. 0건은 이 조건에서 관측한 결과다.',11,dim,False,'left')
    finish(fig,'negative')


def tasks():
    index = {r['group']:r for r in read(OUT/'tasks.csv')}
    fig,p = page('단일 블록 작업에서 유지한 성공과 잃은 성공',
                 '가림판 없는 기존 검사 → 고정 30 mm 가림판과 측면 검사   ·   통 미확인과 배치 거부를 포함한 전체 분모')
    for j,t in enumerate(['장면군','전체','파지 계획 진입','안착 · HOME','엄격한 성공','잃음 / 얻음']):
        label(p,[.144,.285,.438,.6,.748,.888][j],.744,t,12,ink,True)
    for i,(k,t) in enumerate([('previous','기존'),('new','신규'),('random','신규 중 연속'),('positive','신규 중 선별'),('all','전체')]):
        r = index[k]
        y = .651-i*.105
        p.add_patch(Rectangle((.04,y-.047),.92,.094,fc=['#edf3f7','#edf3f7','#f5f8fa','#f5f8fa','#dbf2ed'][i]))
        label(p,.144,y,t,12,dim if i in (2,3) else ink,True)
        label(p,.285,y,r['n'],13,navy,True)
        for x,a,b in ((.438,'clear_plan','cross_plan'),(.6,'clean_arrival_home','arrival_home'),(.748,'clean_recovered','recovered')):
            label(p,x,y,r[a]+' → '+r[b],13,teal if r[a]==r[b] else ink,True)
        label(p,.888,y,r['lost']+' / '+r['gained'],13,red if int(r['lost']) else teal,True)
    label(p,.05,.113,'잃음과 얻음은 같은 초기 장면에서 엄격한 성공 여부가 바뀐 건수다. 신규 하위 두 행은 전체에 중복 합산하지 않았다.',11,dim,False,'left')
    label(p,.05,.055,'두 조건은 정면 가림과 검사 방식이 함께 다르다. 가림판이 같은 대조는 파지 계획에 진입하는 시점까지만 비교했다.',11,dim,False,'left')
    finish(fig,'completion')


if __name__=='__main__':
    views()
    negative()
    tasks()
