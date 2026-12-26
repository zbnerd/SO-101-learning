"""Report figures from the measured ledgers. No simulator inputs to the motion policy."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from phase109_recovery_plot import FONT,ink,red,dim,teal,navy,label
from phase109_observations import OUT,read


def page(title,subtitle):
    fig,ax = plt.subplots(figsize=(13.6,7.4))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    label(ax,.046,.925,title,20,ink,True,'left')
    label(ax,.046,.854,subtitle,12,dim,False,'left')
    return fig,ax


def chart(fig,position):
    ax = fig.add_axes(position)
    ax.set_facecolor('#f5f9fc')
    ax.spines[:].set_visible(False)
    ax.tick_params(labelcolor=dim,color='#c1cddb',labelsize=10)
    ax.grid(lw=.65,color='#dfe8ef')
    ax.set_axisbelow(True)
    return ax


def errors():
    data = read(OUT/'errors.csv')
    valid = [r for r in data if r['source']!='unknown']
    fig,back = page('첫 유효 관측에서의 통 중심과 반경 오차',
         f'신규 300장면 중 {len(valid)}건 측정   ·   통이 확인되지 않은 {300-len(valid)}건은 분포에서 제외하고 전체 분모에 유지')
    for j,(key,title) in enumerate([('center_mm','통 중심의 수평 거리 오차'),('abs_radial_mm','통 외접 반경의 절대오차')]):
        x = .071+j*.485
        ax = chart(fig,[x,.34,.38,.39])
        label(back,x+.19,.773,title+'  (mm)',13,ink,True)
        all_data = np.array([float(r[key]) for r in valid])
        for src,color,name in [('stationary',teal,'정지'),('look',navy,'시야 변경 후')]:
            values = sorted(float(r[key]) for r in valid if r['source']==src)
            ax.step(values,np.arange(1,len(values)+1)/len(values)*100,where='post',lw=2.2,
                    color=color,label=f'{name}  {len(values)}건')
        ax.set(ylim=(0,102),xlim=(0,.8),yticks=[0,25,50,75,100])
        ax.set_yticklabels(['0','25','50','75','100%'])
        pct = np.percentile(all_data,95)
        ax.axvline(pct,color=red,ls='--',lw=1.6)
        ax.legend(loc='upper left',frameon=False,prop=FontProperties(fname=FONT+'Regular.ttc',size=10.5))
        label(back,x+.19,.254,f'중앙값  {np.median(all_data):.3f}     95백분위  {pct:.3f}     최대  {max(all_data):.3f}',12,ink,True)
    label(back,.05,.162,'세로축은 각 집단에서 해당 오차 이하인 비율입니다. 점선은 두 집단을 합친 95백분위입니다.',11,dim,False,'left')
    label(back,.05,.098,'반경의 기준은 시뮬레이터 벽 모서리까지의 104.503 mm입니다. 안전 검사에는 기존 등록 반경 하한 105 mm를 유지했습니다.',11,dim,False,'left')
    fig.savefig(OUT/'errors.png',dpi=150)
    plt.close(fig)


def placement():
    fig,back = page('어깨가 HOME에 있을 때의 배치 경계',
            '관측한 통 중심과 어깨 상자의 수평 거리   ·   회전각 0 rad   ·   등록 반경 105 mm + 외곽 12 mm + 링크 14 mm인 경우')
    ax = chart(fig,[.078,.216,.485,.508])
    u,v = np.meshgrid(np.linspace(164,242,420),np.linspace(-133,-24,420))
    field = np.hypot(u-np.clip(u,38.8353,88.8353),v-np.clip(v,-20.,20.))-131.
    ax.contourf(u,v,field,[-200,0,200],colors=['#fce5dd','#e0f3ef'])
    ax.contour(u,v,field,[0],colors=[red],linewidths=[2])
    ax.set(xticks=[170,190,210,230],yticks=[-120,-100,-80,-60,-40])
    label(back,.32,.767,'가로축은 통 중심 X, 세로축은 Y  (mm)',12,ink,True)
    label(back,.32,.135,'살구색은 0 rad 여유가 0 이하인 영역',11,red,True)
    observations = [x for x in read(OUT/'firstobs/sensing.csv') if x['kind']=='first' and x['center_x']]
    entries = [x for x in observations if 164<float(x['center_x'])*1000<242 and -133<float(x['center_y'])*1000<-24]
    for x in entries:
        seed = x['original'].split('_')[1]
        a,b = float(x['center_x'])*1000,float(x['center_y'])*1000
        flag = x['status']=='placement_infeasible'
        ax.scatter(a,b,s=65,c=red if flag else teal,ec='white',lw=1,zorder=5)
        if flag:
            pos = {'4851002':(181,-43),'4851022':(181,-63),'5942000':(181,-90)}[seed]
            ax.annotate(seed,(a,b),xytext=pos,ha='center',va='center',fontsize=11,fontweight='bold',
                        color=red,arrowprops=dict(arrowstyle='-',color=red,lw=1))
    label(back,.625,.74,'기존 19건에서 확인한 세 장면',13,ink,True,'left')
    for i,x in enumerate(sorted((e for e in entries if e['status']=='placement_infeasible'),key=lambda e:e['original'])):
        y = .646-i*.101
        label(back,.625,y,x['original'].split('_')[1],12,navy,True,'left')
        label(back,.925,y,f"{float(x['zero_mm']):.3f} mm",13,red,True,'right')
    label(back,.625,.335,'오른쪽 수치는 첫 유효 관측에서의 0 rad 여유입니다.',10.5,dim,False,'left')
    label(back,.625,.283,'실제 거부는 HOME 허용 범위 전체를 검사했습니다.',10.5,dim,False,'left')
    label(back,.625,.231,'양수여도 다른 안전 검사와 작업 확인이 필요합니다.',10.5,dim,False,'left')
    label(back,.05,.064,'그림은 관심 구간을 확대한 예입니다. 실제 계산에는 각 관측의 반경과 불확실성을 사용했습니다.',11,dim,False,'left')
    fig.savefig(OUT/'placement.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    errors()
    placement()
