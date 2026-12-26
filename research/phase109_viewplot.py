"""Two diagnostic plots generated only from the reconciled numerical ledgers."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from phase109_viewgrid import OUT,read
from phase109_firstplot import page,label,ink,dim,teal,red,navy


def candidates():
    fig,back = page('어떤 시점에서 통과 블록이 함께 보였나',
          'HOME 고정 시점 345개와 승인된 LOOK 6방향별 13개 시점   ·   각 장면별 깊이 영상으로 검사')
    entries = {k:read(OUT/(k+'.csv')) for k in ('grid','refined')}
    for j,(name,vals) in enumerate(entries.items()):
        left = .115+.449*j
        label(back,left+.172,.769,['HOME에서 카메라만 이동','LOOK 후 상단 카메라 Y 선택'][j],13,ink,True)
        for i,seed in enumerate(('5943002','5943004')):
            y0 = .484-.296*i
            rows = [v for v in vals if v['seed']==seed]
            a = fig.add_axes([left,y0,.345,.222])
            k = ('dx','goal')[j]
            x = sorted({int(v['dy']) for v in rows})
            y = sorted({float(v[k]) for v in rows},reverse=True)
            mat = np.zeros((len(y),len(x)))
            for v in rows:
                mat[y.index(float(v[k])),x.index(int(v['dy']))] = 2 if v['necessary']=='1' else int(v['rim'])
            a.imshow(mat,aspect='auto',interpolation='nearest',vmin=0,vmax=2,
                     cmap=ListedColormap(['#e7edf2','#f5ceba',teal]))
            ticks = [0,len(x)//2,len(x)-1]
            a.set_xticks(ticks,[f'{x[t]:+d}' if x[t] else '0' for t in ticks])
            ticks = range(len(y)) if j else [0,4,7,10,14]
            a.set_yticks(list(ticks),[f'{y[t]:g}' for t in ticks])
            a.tick_params(length=0,pad=4,labelsize=9,labelcolor=dim)
            a.spines[:].set_visible(False)
            a.set_xticks(np.arange(len(x)+1)-.5,minor=True)
            a.set_yticks(np.arange(len(y)+1)-.5,minor=True)
            a.tick_params(which='minor',length=0)
            a.grid(which='minor',color='white',lw=.7)
            if j==0:
                label(back,.043,y0+.11,seed,11,navy,True)
            label(back,left+.35,y0+.11,f'{int((mat==2).sum())}개',11,teal,True,'left')
        label(back,left+.17,.115,['가로 Y, 세로 X 이동량 (mm)','가로 Y (mm), 세로 첫 관절 (rad)'][j],11,ink,True)
    for x,color,s in [(.05,teal,'동시 가시성 후보'),(.278,'#de946b','통 확인 후 추가 조건 미달'),(.56,'#94a7bb','통 미확인 또는 여유·위치 미달')]:
        back.scatter(x,.047,s=100,c=color,marker='s')
        label(back,x+.015,.047,s,10,dim,False,'left')
    fig.savefig(OUT/'candidates.png',dpi=145)
    plt.close(fig)


def outcomes():
    fig,back = page('관측 확인부터 안착과 HOME 복귀까지',
              '동일 장면끼리 비교   ·   왼쪽은 기존 방식, 오른쪽은 추가 관측 방식   ·   각 수치는 해당 조건을 충족한 장면 수')
    totals = {r['cohort']:r for r in read(OUT/'totals.csv')}
    bands = [('focus','관측 거부 2건'),('success','기존 성공 13건'),('veto','기존 기타 거부 4건'),
             ('random','신규 무작위 12건'),('occlusion','신규 가림 8건')]
    cols = [('selected','대상 선택'),('hold','파지 유지'),('verified','안착 확인'),('recovered','안착 + HOME')]
    for j,(_,title) in enumerate(cols):
        label(back,.345+.174*j,.744,title,13,ink,True)
    for i,(key,title) in enumerate(bands):
        row = totals[key]
        y = .641-.112*i
        label(back,.052,y,title,12,navy,True,'left')
        for j,(metric,_) in enumerate(cols):
            x = .345+.174*j
            a,b = int(row['before_'+metric]),int(row[metric])
            bg,fg = ('#dbf2ec',teal) if b>a else ('#fde7dd',red) if b<a else ('#eff3f7',dim)
            back.add_patch(plt.Rectangle((x-.083,y-.047),.166,.094,color=bg))
            label(back,x,y,f'{a}   →   {b}',14,fg,True)
    label(back,.05,.085,'가림군은 의도적으로 뽑은 별도 진단군입니다. 미확인과 안전 정지도 각 집단의 전체 분모에 포함했습니다.',11,dim,False,'left')
    fig.savefig(OUT/'outcomes.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    candidates()
    outcomes()
