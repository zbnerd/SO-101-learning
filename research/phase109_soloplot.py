"""Korean figures from paired outcome and read-only challenge ledgers."""
import numpy as np
from phase109_firstplot import page,label,teal,red,navy,dim,ink,plt,chart
from phase109_soloscore import OUT,read


def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def completion():
    by = {r['cohort']:r for r in read(OUT/'totals.csv')}
    req = [x for x in read(OUT/'paired.csv') if x['request']=='1']
    fig,ax = page('빈 통에서 안착과 HOME까지 마친 장면',
        '같은 장면을 두 방식으로 비교   ·   추가 관측을 요청하지 않은 정지 장면도 포함   ·   숫자는 완료 / 전체')
    cols = (.055,.301,.422,.544)
    for x,txt in zip(cols,('장면','8방향','90° 한 대','추가 요청')):
        label(ax,x,.729,txt,12,dim,True,'left' if x==cols[0] else 'center')
    for i,(key,txt) in enumerate([('recovered','앞서 복구'),('success','그 외 기존 성공'),
                           ('stop','기존 정지'),('random','신규 무작위'),('positive','신규 +Y 선별')]):
        y = .636-i*.107
        row = by[key]
        ax.axhline(y+.055,xmin=.048,xmax=.596,lw=1,color='#d9e3ed')
        label(ax,cols[0],y,txt,13,ink,False,'left')
        for x,k,col in zip(cols[1:],('before_recovered','recovered','request'),(navy,teal,dim)):
            value = row[k]+(' / '+row['n'] if k!='request' else '건')
            label(ax,x,y,value,14,col,True)
    label(ax,.801,.726,'추가 관측과 검사에 걸린 시간',13,ink,True)
    label(ax,.801,.665,f'요청 {len(req)}건의 CPU 경과 시간 (ms)',11,dim)
    panel = chart(fig,[.69,.267,.229,.33])
    for i,(name,col) in enumerate([('eight_ms',navy),('single_ms',teal)]):
        samples = np.array([float(x[name]) for x in req])
        panel.scatter(samples,1-i+np.linspace(-.125,.125,len(req)),s=28,color=col,alpha=.57,edgecolor='none')
        median = np.median(samples)
        panel.plot([median]*2,[1-i-.21,1-i+.21],lw=2.5,color=col)
        label(panel,median,1-i+.38,f'{median:.1f}',12,col,True)
        label(ax,.664,.267+.33*(1.4-i)/2,'8방향' if i==0 else '한 대',11,col,True)
    panel.set(xlim=(0,375),ylim=(-.4,1.6),yticks=[],xticks=[0,100,200,300])
    label(ax,.801,.171,'색 막대는 중앙값',10,dim)
    label(ax,.05,.076,'시뮬레이션 시간과 CPU 경과 시간은 별개다. 빈 통에서의 완료 여부만으로 장애물 검출을 판단할 수 없다.',12,dim,False,'left')
    finish(fig,'tasks')


def comparison():
    vals = {(x['part'],x['group']):x for x in read(OUT/'probe_totals.csv')}
    fig,ax = page('장애물이 있는데도 바닥 검사를 통과한 횟수',
         '안착 직전 40개 자세의 깊이 영상 검사   ·   각 행의 분모는 장애물 배치 수   ·   적을수록 안전')
    for j,(part,name) in enumerate([('standard','고정 위치 14곳'),('targeted','빈 통에서 바닥 점이 멀었던 9곳')]):
        x0 = .054+j*.472
        label(ax,x0,.749,name,15,ink,True,'left')
        for k,(txt,pos) in enumerate([('한 변',0),('배치',.094),('8방향',.198),('한 대',.293),('차이',.381)]):
            label(ax,x0+pos,.66,txt,11,dim,True,'left' if not k else 'center')
        for i,w in enumerate((28,12,6,3,'all')):
            row = vals.get((part,str(w)+'mm' if w!='all' else 'all'))
            y = .582-i*.088
            ax.axhline(y+.044,xmin=x0,xmax=x0+.413,lw=.9,color='#d9e3ed')
            label(ax,x0,y,'합계' if w=='all' else str(w)+' mm',12,ink,w=='all','left')
            if not row:
                label(ax,x0+.232,y,'실험 설계에서 제외',11,dim)
                continue
            diff = int(row['single'])-int(row['eight'])
            for val,pos,col in [(row['n'],.094,dim),(row['eight'],.198,navy),(row['single'],.293,teal),
                                (f'{diff:+d}' if diff else '0',.381,red if diff else dim)]:
                label(ax,x0+pos,y,val,13,col,True)
    label(ax,.054,.123,'3 mm 상자는 높이 5 mm, 나머지는 정육면체다. 각 배치에서 두 방식이 같은 기본 깊이 영상을 받았다.',11,dim,False,'left')
    label(ax,.054,.065,'같은 자세에 여러 위치와 크기를 적용했다. 배치 수를 서로 독립인 작업 횟수나 실제 충돌 횟수로 해석할 수 없다.',11,dim,False,'left')
    finish(fig,'obstacles')


def evidence():
    false = read(OUT/'false_clear.csv')
    examples = [x for x in false if x['verdict']=='single_only' and x['all_single_hidden']=='1']
    row = min(examples,key=lambda x:(x['subset']!='standard',-int(x['width']),int(x['seed'])))
    fig,ax = page('한 대에서 사라진 거부 근거가 어디에 있었나',
        f"장면 {row['seed']}   ·   중심에서 ({row['x_mm']}, {row['y_mm']}) mm   ·   폭 {row['width']} mm, 높이 {row['height']} mm   ·   깊이가 0.05 mm 넘게 가까워진 픽셀 수")
    visible = np.array(row['visible'].split(),int)
    potential = np.array(row['possible'].split(),int)
    assert len(visible)==13
    panel = chart(fig,[.073,.416,.87,.312])
    xx = np.arange(13)
    panel.grid(axis='x',visible=False)
    panel.bar(xx,potential,.68,color='#cfdae4')
    panel.bar(xx,visible,.68,color=[navy]*5+[teal]+[red]*7)
    panel.set(xticks=xx,xticklabels=['Top','1','2','3','4','90°','0°','180°','270°','45°','135°','315°','225°'],
              xlim=(-.55,12.55),ylim=(0,max(potential)*1.29),yticks=[])
    for x,p,v in zip(xx,potential,visible):
        label(panel,x,p+max(potential)*.12,str(v)+' / '+str(p),11,ink,True)
    label(ax,.22,.32,'기존 5시점',12,navy,True)
    label(ax,.442,.32,'고정 한 대',12,teal,True)
    label(ax,.72,.32,'8방향 방식이 더 확인한 7시점',12,red,True)
    label(ax,.05,.789,'막대 위 숫자는 실제로 보인 픽셀 / 상자만 있을 때 가능한 픽셀',11,dim,False,'left')
    label(ax,.05,.216,f"돌출점 수     90° 결합 {row['solo_raised']}개    ·    8방향 전체 결합 {row['raised_all']}개    ·    2개 이상이면 거부",15,ink,True,'left')
    label(ax,.05,.11,'보이는 픽셀 중 통 안쪽과 높이 범위를 통과한 점만 돌출점으로 센다. 바닥의 거리 검사와 돌출점 검사는 별개다.',12,dim,False,'left')
    finish(fig,'evidence')


if __name__=='__main__':
    completion()
    comparison()
    evidence()
