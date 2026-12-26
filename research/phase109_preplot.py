"""Build three Korean figures from verified numerical ledgers."""
from matplotlib.patches import Rectangle
from phase109_firstplot import page,label,teal,red,navy,dim,ink,plt
from phase109_prescore import OUT,read
from phase109_preaudit import POLICIES

PALE = '#e8eff4'


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def bar(ax,x,y,width,value,limit,color):
    for amount,shade in [(1,PALE),(value/max(limit,1),color)]:
        ax.add_patch(Rectangle((x,y-.017),amount*width,.034,facecolor=shade,edgecolor='none'))
    label(ax,x+width+.018,y,str(value),13,color,True,'left')


def guards(data):
    a = data['prior','main','all']
    b = data['new','main','all']
    fig,ax = page('하강 전 8방향 확인과 첫 관측 유지의 효과',
        '기존 8방향 검사를 거리 초과 시에만 쓰던 조건과 비교   ·   막대는 장애물을 놓치고 승인한 횟수')
    names = ('기존 방식','첫 돌출 증거 유지','승인 전 8방향','두 변경 모두')
    for j,r in enumerate([a,b]):
        left = .273+.375*j
        title = ('기존' if not j else '신규')+f" {r['poses']}자세  /  배치 {int(r['n']):,}건"
        label(ax,left,.738,title,14,ink,True,'left')
        for i,(key,name,color) in enumerate(zip(POLICIES,names,(red,navy,teal,teal))):
            y = .628-i*.123
            if not j:
                label(ax,.05,y,name,14,ink,True,'left')
            bar(ax,left,y,.232,int(r[key]),int(r['baseline']),color)
    label(ax,.05,.151,'열마다 기준선의 오승인 수를 막대의 최댓값으로 삼았다. 같은 배치에서 두 변경이 함께 영향을 줄 수 있다.',11,dim,False,'left')
    label(ax,.05,.084,'기존 규격 83건씩을 비교했다. 별도 2×2×4 mm 시험과 빈 통 대조는 제외했다.',11,dim,False,'left')
    finish(fig,'guards')


def sizes(data):
    fig,ax = page('상자의 크기에 따라 달라지는 오승인',
        '기존과 신규 자세를 합친 정지 검사   ·   한 번에 한 개씩 바닥에 배치   ·   하강 명령 없음')
    cols = [.05,.28,.46,.63,.83]
    for i,(x,s) in enumerate(zip(cols,['폭 × 폭 × 높이','배치 수','기존 방식','두 변경 모두','변경 후 오승인율'])):
        label(ax,x,.73,s,13,dim,True,'left' if not i else 'center')
    for n,w in enumerate([28,12,6,3,2]):
        y = .637-.105*n
        r = data['all','stress' if w==2 else 'main',f'{w}mm']
        if w==2:
            ax.add_patch(Rectangle((.042,y-.05),.91,.102,facecolor='#fff2e8',edgecolor='none'))
        ax.axhline(y+.052,xmin=.043,xmax=.95,lw=.8,color='#d4e1eb')
        h = {2:4,3:5}.get(w,w)
        label(ax,.05,y,f'{w} × {w} × {h} mm',13,ink,True,'left')
        rate = int(r['combined'])/int(r['n'])*100
        for x,val,color in zip(cols[1:],[f"{int(r['n']):,}",r['baseline'],r['combined'],f'{rate:.2f}%'],
                               (dim,navy,teal if not rate else red,teal if not rate else red)):
            label(ax,x,y,val,14,color,True)
    label(ax,.05,.117,'색을 칠한 행은 더 작은 장애물을 사용한 별도 한계 시험이다. 기존 규격 83건의 분모에 포함하지 않는다.',11,dim,False,'left')
    label(ax,.05,.059,'한 자세를 여러 번 사용했으므로 이 비율은 실제 현장에서의 충돌 확률을 뜻하지 않는다.',11,dim,False,'left')
    finish(fig,'sizes')


def tasks():
    groups = {r['group']:r for r in read(OUT/'totals.csv')}
    times = {(r['part'],r['branch']):r for r in read(OUT/'timing.csv')}
    fig,ax = page('빈 통에서의 작업 완료와 추가 검사 비용',
        '양쪽 모두 안착과 HOME에 더해 파지·운반의 엄격한 기준까지 충족해야 성공으로 집계')
    for j,(x,txt) in enumerate(zip([.05,.278,.425,.57],('장면','안착·HOME','기존 성공','변경 후 성공'))):
        label(ax,x,.732,txt,12,dim,True,'left' if not j else 'center')
    for i,(key,title) in enumerate([('recovered','앞서 복구한 11건'),('prior','기존 전체'),
                                    ('random','신규 무작위'),('positive','신규 +Y 선별'),('new','신규 전체')]):
        row = groups[key]
        y = .638-.105*i
        ax.axhline(y+.052,xmin=.045,xmax=.632,color='#d5e2ea',lw=.9)
        label(ax,.05,y,title,13,ink,True,'left')
        for x,k,col in zip([.278,.425,.57],['complete','base_recovered','recovered'],[ink,navy,teal]):
            label(ax,x,y,row[k]+' / '+row['n'],14,col,True)
    label(ax,.801,.727,'추가 8방향 촬영 및 검사',13,ink,True)
    for j,(key,name) in enumerate([('primary','기본 승인 직전'),('recovery','거리 초과 후 복구')]):
        z = times['all',key]
        y = .615-.216*j
        label(ax,.801,y,name+'  ·  '+z['n']+'건',12,dim)
        label(ax,.801,y-.078,f"{float(z['wall_ms_median']):.1f} ms",19,teal,True)
    label(ax,.801,.216,'변경 후 CPU 경과 시간 중앙값',10,dim)
    label(ax,.05,.098,'첫 행은 기존 전체에 포함된다. 안착·HOME 열은 변경 후 독립 채점 결과다. 추가 관측 중 모의 물리 시간은 흐르지 않는다.',11,dim,False,'left')
    finish(fig,'tasks')


if __name__=='__main__':
    data = {(r['part'],r['suite'],r['group']):r for r in read(OUT/'probe_totals.csv')}
    guards(data)
    sizes(data)
    tasks()
