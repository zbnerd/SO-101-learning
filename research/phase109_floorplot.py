"""Visualize the fixed-grid comparison, candidate pass counts and actual completions."""
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm,ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
from phase109_firstplot import page,label,ink,teal,red,dim,navy
from phase109_floorscore import OUT,read,TARGETS,ANGLES


def grids():
    fig,bg = page('추가 관측으로 바닥의 어느 부분이 보였나',
        '같은 17 × 17 격자에서 가장 가까운 바닥 점까지의 수평 거리   ·   중앙이 통 중심, 격자 간격은 5 mm')
    entries = read(OUT/'cameras.csv')
    cmap = ListedColormap(['#e8f4f5','#abdcd5','#58b9ad','#107971','#f4a65a','#bf4729'])
    norm = BoundaryNorm([0,1,2,3,4.50001,8,20],cmap.N,clip=True)
    for j,seed in enumerate(TARGETS):
        data = [x for x in entries if x['seed']==seed]
        base, = [r for r in data if r['camera']=='original']
        chosen, = [r for r in data if r['used']=='1']
        left = .07+j*.484
        label(bg,left+.18,.746,seed,14,ink,True)
        for k,row in enumerate((base,chosen)):
            x = left+.214*k
            d = np.fromstring(row['grid_um'],sep=' ').reshape(17,17).T/1000
            ax = fig.add_axes([x,.349,.177,.325])
            ax.imshow(d,cmap=cmap,norm=norm,origin='lower',extent=(-42.5,42.5,-42.5,42.5))
            ax.set(xticks=[-40,0,40],yticks=[-40,0,40])
            ax.tick_params(labelcolor=dim,labelsize=9,color=dim,length=2)
            ax.spines[:].set_visible(False)
            if k:
                ax.set_yticks([])
            if k==0:
                wx,wy = float(row['worst_x_mm']),float(row['worst_y_mm'])
                ax.plot(wx,wy,marker='s',mfc='none',mec=ink,ms=12,mew=1.6,clip_on=False)
            txt = '기존 5시점' if k==0 else '추가 후'
            label(bg,x+.088,.266,txt+'   '+format(float(row['locked_mm']),'.3f')+' mm',11,red if k==0 else teal,True)
            label(bg,x+.088,.214,'기준 초과  '+row['unseen']+'개',10.5,dim)
    for j,txt in enumerate(['0~1','1~2','2~3','3~4.5','4.5 초과~8','8 이상']):
        x = .082+j*.143
        bg.add_patch(Rectangle((x,.109),.024,.034,color=cmap(j)))
        label(bg,x+.033,.126,txt,10.5,ink,False,'left')
    label(bg,.05,.049,'주황과 빨강은 4.5 mm를 넘습니다. 네모는 기존 최댓값의 위치입니다. 축과 색의 단위는 mm입니다.',10.5,dim,False,'left')
    fig.savefig(OUT/'grid.png',dpi=150)
    plt.close(fig)


def candidates():
    fig,bg = page('어떤 경사 시점이 미확인 영역을 줄였나',
        '각 칸은 기존 시점에 해당 방향을 추가했을 때 원래 격자에서 측정한 최대 거리(mm)입니다. 전체는 8방향을 함께 쓴 경우입니다.')
    entries = read(OUT/'cameras.csv')
    seeds = list(TARGETS)+[r['seed'] for r in entries if r['camera']=='original' and r['seed'] not in TARGETS]
    titles = ['기존',*[str(x)+'°' for x in ANGLES],'전체']
    for j,t in enumerate(titles):
        label(bg,.174+.083*j,.75,t,11,navy,True)
    dy = min(.10,.51/len(seeds))
    for i,seed in enumerate(seeds):
        y = .70-(i+.5)*dy
        label(bg,.084,y,seed,11,ink,True)
        for j,row in enumerate(x for x in entries if x['seed']==seed):
            x = .174+.083*j
            ok = row['status']=='pass'
            used = row['used']=='1'
            rect = Rectangle((x-.039,y-dy*.46),.078,dy*.92,
                    fc=teal if used else '#daf2ec' if ok else '#fce9df',edgecolor='none')
            bg.add_patch(rect)
            label(bg,x,y,format(float(row['locked_mm']),'.2f'),10.4,
                  'white' if used else teal if ok else red,used)
    label(bg,.05,.134,'진한 청록은 채택, 연한 청록은 두 격자 모두 통과, 연한 주황은 거부입니다. 통과한 후보 중 하나만 실제 하강 검사로 보냅니다.',10.6,dim,False,'left')
    label(bg,.05,.072,'각도는 +Y 쪽 카메라 배치의 방위각입니다. 반대편 통에는 Y를 반전합니다. 수치 표시는 반올림하며 판정에는 원래 값을 씁니다.',10.6,dim,False,'left')
    fig.savefig(OUT/'candidates.png',dpi=150)
    plt.close(fig)


def completion():
    totals = {x['group']:x for x in read(OUT/'totals.csv')}
    fig,bg = page('바닥을 확인한 뒤 어디까지 완료했나',
        '같은 장면에서 기존 방식 → 추가 관측 방식   ·   단위는 장면 수이며 앞 단계의 거부도 각 집단에 포함합니다.')
    cols = dict(transfer='운반 도착',fresh='바닥 확인',verified='안착 확인',recovered='안착 + HOME')
    for j,title in enumerate(cols.values()):
        label(bg,.35+.176*j,.74,title,12,ink,True)
    for i,(key,title) in enumerate([('focus','요청한 두 장면'),('other_floor','기타 바닥 거부'),
            ('success','기존 성공'),('other_stop','기타 정지'),('random','신규 무작위'),('positive','신규 +Y')]):
        row = totals[key]
        y = .65-i*.086
        label(bg,.05,y,f"{title}  ({row['n']}건)",11.5,navy,True,'left')
        for j,k in enumerate(cols):
            a,b = int(row['before_'+k]),int(row[k])
            x = .35+.176*j
            bg.add_patch(Rectangle((x-.085,y-.039),.17,.078,
                fc='#daf2ec' if b>a else '#fce9df' if b<a else '#eef4f7',edgecolor='none'))
            label(bg,x,y,f'{a}  →  {b}',12,teal if b>a else red if b<a else dim,True)
    label(bg,.05,.094,'신규 +Y 집단은 정지 관측에서 통 중심 Y가 150 mm 이상이고 어깨 검사를 통과한 장면을 따로 모았습니다.',11,dim,False,'left')
    fig.savefig(OUT/'completion.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    grids()
    candidates()
    completion()
