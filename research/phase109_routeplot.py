"""Korean figures. Validation errors and closed-loop completions are different outcomes."""
from matplotlib.patches import Rectangle
import numpy as np
from phase109_firstplot import page,label,ink,navy,red,teal,dim,plt,chart
from phase109_routebank import OUT,read,schedule

MONO=OUT.parent/'phase10-mono-v1'
NAMES={'mse':'단일 회귀','directional':'방향 조건부 회귀','diffusion':'Diffusion',
       'direct':'직접','rules':'규칙','kmeans':'k-means','above':'고정 상단','rrt':'RRT-Connect'}


def finish(fig,name,folder=OUT):
    fig.savefig(folder/(name+'.png'),dpi=150)
    plt.close(fig)


def curve():
    fig,p=page('경유점 학습은 세 모델에서 어떻게 진행됐나',
       '시드 3개의 평균과 최솟값~최댓값   ·   파랑은 학습, 주황은 검증   ·   세로축은 정규화한 제곱 오차의 로그 눈금')
    data=read(OUT/'loss.csv')
    for j,key in enumerate(('mse','directional','diffusion')):
        x=.065+j*.318
        label(p,x+.122,.738,NAMES[key],14,ink,True)
        ax=chart(fig,[x,.245,.25,.43])
        steps=sorted({int(r['update']) for r in data})
        for f,c in (('train',navy),('validation',red)):
            a=np.array([[float(r[f]) for r in data if r['model']==key and int(r['update'])==v] for v in steps])
            ax.plot(steps,a.mean(1),lw=2,color=c)
            ax.fill_between(steps,a.min(1),a.max(1),color=c,alpha=.13)
        ax.set_yscale('log')
        ax.set_xticks([0,600,1200,1800])
        ax.set_xlabel('Update',color=dim)
    label(p,.045,.108,'회귀는 경유점을 직접 예측한다. Diffusion 학습에서는 잡음을 더한 경유점과 시각을 조건으로 원래 값을 복원한다.',11,dim,False,'left')
    label(p,.045,.051,'모델마다 손실의 입력 조건과 축 범위가 다르다. 최종 작업 성능은 동일한 MuJoCo 장면에서 따로 비교했다.',11,dim,False,'left')
    finish(fig,'learning')


def completion():
    data=read(OUT/'decisions.csv')
    cases=sorted({r['case'] for r in data})
    table={(r['case'],r['model'],r['budget']):r for r in data}
    modes=[('direct','full'),('above','full'),('rules','full'),('rrt','full'),('kmeans','full'),
           ('mse','full'),('directional','full'),('diffusion','k1'),('diffusion','k3'),('diffusion','k32')]
    fig,p=page('같은 출발 상태에서 안착과 HOME까지 마친 장면',
               '청록은 엄격한 성공, 주황은 경로 승인 후 미완료, 회색은 승인 경로 없음   ·   3열마다 파지 시작 상태가 바뀐다.')
    for j in range(12):
        label(p,.291+j*.049,.745,str(j+1),11,dim,True)
    label(p,.91,.745,'완료',12,ink,True)
    for i,(m,b) in enumerate(modes):
        y=.689-.052*i
        name=NAMES[m]+('   K='+b[1:] if b!='full' else '')
        label(p,.046,y,name,11,ink,True,'left')
        count=0
        for j,k in enumerate(cases):
            r=table[k,m,b]
            count+=int(r['strict'])
            c=teal if r['strict']=='1' else red if r['plan']=='1' else '#e0e9f0'
            p.add_patch(Rectangle((.27+j*.049,y-.021),.042,.042,fc=c))
        label(p,.91,y,f'{count} / 12',12,navy,True)
    label(p,.046,.117,'각 칸은 해당 방식이 사전에 고른 한 경로의 결과다. 같은 장면에서 후보를 여러 개 제안해도 성공은 한 번만 센다.',11,dim,False,'left')
    label(p,.046,.062,'장면 번호는 개발 원장 d00b0부터 d03b2 순서다. K는 검사할 후보의 최대 개수다.',11,dim,False,'left')
    finish(fig,'completion')


def budget():
    metrics={(r['model'],r['budget']):r for r in read(OUT/'metrics.csv')}
    rmse={(r['model'],r['k']):r for r in read(OUT/'rmse.csv')}
    fig,p=page('후보 수가 늘 때 경로 오차와 실제 완료가 함께 변하는가',
           '검증 13장면에서 가장 가까운 후보의 관절 오차를 계산하고, 별도 개발 12장면에서 운반을 실행했다.')
    for x,k in zip((.145,.338,.52,.666,.831),('방식','검증 RMSE (rad)','계획 승인','엄격한 성공','평균 계획 시간')):
        label(p,x,.757,k,12,ink,True)
    methods=[('mse',1),('directional',3),('kmeans',3)]+[('diffusion',k) for k in (1,3,4,8,16,32)]
    for i,(mode,k) in enumerate(methods):
        y=.696-.061*i
        a=metrics[mode,'k'+str(k)]
        b=rmse[mode,str(k)]
        p.add_patch(Rectangle((.04,y-.026),.92,.052,fc='#e3f3f1' if i>=3 else '#edf3f8'))
        for x,v in zip((.145,.338,.52,.666,.831),(NAMES[mode]+f'  × {k}',format(float(b['mean_rad']),'.5f'),
                         a['plan']+' / 12',a['strict']+' / 12',format(float(a['mean_ms'])/1000,'.2f')+' 초')):
            label(p,x,y,v,11,teal if x==.666 else navy,True)
    label(p,.045,.11,'RMSE는 교사 경로마다 가장 가까운 후보를 사후에 골라 계산한 값이다. 제어기는 이 정답을 받지 않는다.',11,dim,False,'left')
    label(p,.045,.055,'시간에는 경유점 생성과 안전 검사·서보 미리보기를 포함한다. 여러 CPU 작업을 동시에 실행한 실측값이다.',11,dim,False,'left')
    finish(fig,'budget')


def crossings():
    data=read(OUT/'candidates.csv')
    walls={r['case']:r['wall'] for r in schedule()}
    fig,p=page('어디로 통과했고, 어디서 작업이 끝났나',
        '회색은 등록된 벽 단면이다. 운반 중 벽의 중심 평면에 가장 가까웠던 집게 끝의 위치를 표시했다.')
    for j,(case,subtitle) in enumerate([('d00b1','얇은 벽'),('d01b1','높은 벽'),('d02b1','낮은 벽')]):
        x=.061+.321*j
        label(p,x+.132,.746,case+'   '+subtitle,13,ink,True)
        ax=chart(fig,[x,.305,.26,.393])
        cx,width,h=np.array(walls[case])*1000
        ax.add_patch(Rectangle((cx-width/2,0),width,h,fc='#cad6e2',ec='#a7b7c6',lw=.8))
        rows=[r for r in data if r['case']==case and r['executed']=='1' and r['measured_x']]
        for r in sorted(rows,key=lambda r:r['model']=='diffusion'):
            learned=r['model']=='diffusion'
            ax.scatter(float(r['measured_x'])*1000,float(r['measured_z'])*1000,
                       s=78 if learned else 52,marker='o' if learned else 'D',
                       edgecolors=ink if learned else 'white',linewidths=1.1,
                       c=teal if r['strict']=='1' else red,alpha=.82,zorder=3 if learned else 2)
        ax.set(xlim=(382,118),ylim=(0,250),xticks=[350,300,250,200,150],yticks=range(0,251,50))
        if j==0:
            ax.set_ylabel('z (mm)',color=dim)
        ax.set_xlabel('x (mm)',color=dim)
        passed=sum(int(r['strict']) for r in rows)
        seated=sum(int(r['seated60']) for r in rows)
        label(p,x+.13,.188,f'실행 {len(rows)}   ·   안착 {seated}   ·   완료 {passed}',12,ink,True)
    label(p,.045,.104,'원은 Diffusion, 마름모는 다른 방법이다. 청록은 엄격한 성공, 주황은 미완료다. 같은 위치에 여러 점이 겹친다.',11,dim,False,'left')
    label(p,.045,.049,'개별 경로의 실행 수에는 상한 확인용 실행도 포함된다. 안착 후 HOME이 막히면 운반에 성공해도 완료로 세지 않는다.',11,dim,False,'left')
    finish(fig,'crossings')


def camera():
    data=read(MONO/'totals.csv')
    fig,p=page('270° 한 대와 필요할 때 90°를 더 읽는 방식',
         '두 블록에서는 파지 계획 오승인, 단일 블록에서는 엄격한 성공을 센다. 90° 추가 방식 → 270° 한 대 순서다.')
    for x,k in zip((.12,.30,.49,.67,.861),('장면군','두 블록 오승인','단일 블록 성공','추가 촬영 수','동일 궤적')):
        label(p,x,.728,k,12,ink,True)
    for i,(r,name) in enumerate(zip(data,('기존','신규','합계'))):
        y=.602-i*.133
        p.add_patch(Rectangle((.04,y-.057),.92,.114,fc='#edf3f8' if i<2 else '#dcf2ef'))
        vals=[name,r['Cross']+' → '+r['Mono']+' / '+r['controls'],
              r['prior_recovered']+' → '+r['recovered']+' / '+r['n'],
              f"{int(r['prior_views'])+int(r['Cross_views'])} → {int(r['views'])+int(r['Mono_views'])}",
              r['same']+' / '+r['n']]
        for x,v in zip((.12,.30,.49,.67,.861),vals):
            label(p,x,y,v,13,navy,True)
    label(p,.046,.169,'같은 수의 블록을 두고 두 방식을 대조했다. 두 블록 시험은 파지 계획에 들어가기 직전에 중단했다.',11,dim,False,'left')
    label(p,.046,.098,'회전 전에 통을 확인하지 못했던 네 장면은 고정 시점 100개씩을 따로 검사했으며 모두 미복구로 기록했다.',11,dim,False,'left')
    finish(fig,'camera',MONO)


if __name__=='__main__':
    curve()
    completion()
    budget()
    crossings()
    camera()
