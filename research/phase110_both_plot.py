"""Compare the paired controllers on all valid layouts, keeping early stops visible."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,ink,dim,teal,navy,plt
from phase110_layouts import OUT,read

NAMES = ('기존 방식','블록 면적 기준','신경망 시점 선택')
COLORS = (navy,'#597b99',teal)


def overview():
    summary = read(OUT/'summary.csv')
    fig,b = page('양쪽 위치 랜덤 30장면에서 안착과 HOME 복귀까지',
                 '같은 초기 상태에서 세 방식 비교   ·   원형 15개와 사각 15개   ·   출발하지 못한 경우도 분모에 포함')
    for i,group in enumerate(('all','round_bin','square_bin')):
        rows=[r for r in summary if r['shape']==group]
        y = .73-i*.204
        label(b,.048,y-.046,('전체','원형 통','사각 통')[i],14,ink,True,'left')
        for j,(row,title,c) in enumerate(zip(rows,NAMES,COLORS)):
            k,n = int(row['recovered']),int(row['n'])
            label(b,.298,y-j*.055,title,11,dim,False,'right')
            for pos in range(n):
                x = .323+pos*.0163
                b.add_patch(Rectangle((x,y-j*.055-.017),.013,.034,color=c if pos<k else '#e8eff4',lw=0))
            label(b,.886,y-j*.055,f'{k} / {n}   ({k/n:.1%})',11.3,c,True)
    label(b,.048,.13,'짙은 칸 하나가 작업 완료 1건입니다. 막대는 건수를 나타내며 아래 그림에서 배치별로 대조할 수 있습니다.',11,dim,False,'left')
    label(b,.048,.073,'완료 조건은 파지 유지, 마지막 60프레임 안착, 마지막 15프레임 HOME, 센서 확인과 Strict 판정입니다.',11,dim,False,'left')
    fig.savefig(OUT/'completion.png',dpi=150,facecolor='white')
    plt.close(fig)


def cases():
    rows = read(OUT/'trials.csv')
    items = read(OUT/'paired.csv')
    fig,b = page('어느 장면에서 결과가 달라졌나',
                 '각 열은 같은 배치의 세 번의 실행입니다. 시드의 앞 세 자리 691을 생략했습니다. 진한 초록색이 최종 완료입니다.')
    color = dict(done=teal,post=navy,obs='#d67b46',still='#e1e9f1')
    def status(r):
        if int(r['recovered']):
            return 'done'
        if int(r['plan']):
            return 'post'
        return 'obs' if int(r['moved']) else 'still'
    for i,group in enumerate(('round_bin','square_bin')):
        group_rows = [r for r in items if r['shape']==group]
        y = .742-i*.32
        label(b,.049,y,'원형 통' if not i else '사각 통',13,ink,True,'left')
        for j,method in enumerate(('base','geometry','learned')):
            label(b,.184,y-.061-j*.069,NAMES[j],11,dim,False,'right')
            for k,row in enumerate(group_rows):
                x = .22+k*.0511
                r, = [v for v in rows if v['method']==method and v['seed']==row['seed']]
                if j==0:
                    label(b,x,y,r['seed'][3:],10,ink)
                cy=y-.061-j*.069
                b.add_patch(Rectangle((x-.022,cy-.029),.044,.058,color=color[status(r)],lw=0))
                if int(r['changed']):
                    label(b,x,cy,'V',10,ink if status(r)=='still' else 'white',True)
    for k,(key,name) in enumerate(zip(color,('완료','접근 계획 후 미완료','계획 전 이동 후 정지','미출발'))):
        x=.05+.183*k
        b.add_patch(Rectangle((x,.071),.014,.027,color=color[key],lw=0))
        label(b,x+.023,.084,name,10.4,dim,False,'left')
    label(b,.796,.084,'V   기본 시점에서 변경',10.4,ink,True,'left')
    fig.savefig(OUT/'scenes.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    overview()
    cases()
