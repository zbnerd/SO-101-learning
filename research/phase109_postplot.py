"""Reproduce the two report figures from numeric ledgers. No state or sensor frames."""
import json
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

from phase109_shoulder import OUT,clearance
from phase109_recovery_plot import FONT,ink,red,dim,teal,navy,label
from phase109_recovery_score import read


def shoulder(rows):
    fig,back = plt.subplots(figsize=(13.6,6.6))
    fig.subplots_adjust(0,0,1,1)
    back.set(xlim=(0,1),ylim=(0,1))
    back.set_axis_off()
    label(back,.042,.916,'어깨가 HOME 허용 범위에 들어서면 두 장면 모두 안전 여유 부족',21,ink,True,'left')
    label(back,.042,.846,'관측한 통 외곽과 어깨 상자 사이의 거리에서 기존 여유를 뺀 값   ·   0 mm 초과 시에만 다음 검사로 진행',
          12,dim,False,'left')
    for j,seed in enumerate(('4851002','4851022')):
        obs = sorted([r for r in rows if r['seed']==seed],key=lambda x: float(x['pad_mm']))
        ax = fig.add_axes([.082+j*.482,.245,.38,.465])
        ax.set_facecolor('#f7fafc')
        q = np.linspace(-.22,.22,1001)
        ax.axvspan(-.01,.01,facecolor='#bfdae6',alpha=.9)
        ax.axhline(0,color=ink,lw=1.5,ls='--')
        for k,r in enumerate(obs):
            vals = [float(r[n]) for n in ('center_x','center_y','radius_mm','pad_mm')]
            slack = clearance(q,*vals)
            color = red if k==0 else navy
            ax.plot(q,slack,color=color,lw=2.5,label=['첫 관측','재관측'][k])
            ax.scatter(0,clearance(0,*vals),s=40,zorder=4,c=color)
        ax.set_ylim([(-8.6,1.9),(-1,2.1)][j])
        ax.set_xlim(-.22,.22)
        ax.set_xticks([-.2,-.1,0,.1,.2])
        ax.grid(axis='y',lw=.7,color='#dde6ec')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(labelcolor=dim,color='#c1cddb',labelsize=11)
        ax.legend(loc='upper center',frameon=False,ncol=2,prop=FontProperties(fname=FONT+'Regular.ttc',size=11))
        label(back,.272+.482*j,.766,'bin_'+seed,15,ink,True)
        best = max(float(r['home_upper_mm']) for r in obs)
        label(back,.272+.482*j,.13,f'HOME 범위 전체에서 최대 잔여 여유  ≤  {np.ceil(best*1000)/1000:.3f} mm',
              12,red,True)
    label(back,.5,.053,'가로축은 어깨 회전각 (rad)   ·   세로축은 잔여 여유 (mm, 패널별 눈금 상이)   ·   하늘색은 HOME 허용 범위 ±0.01 rad',
          11,dim)
    fig.savefig(OUT/'shoulder.png',dpi=155)
    plt.close(fig)


def result(r):
    if int(r['recovered']):
        return f"완료   {float(r['sim_s']):.2f}초",teal,'#dff3ef'
    if r['reason']=='horizon':
        return ('복귀 시간 초과' if r['failure']=='RETURN_HOME' else '시간 초과'),red,'#fbe6dc'
    if int(r['verified']):
        return '복귀 보류',red,'#fbe6dc'
    if int(r['transfer']):
        return '배치 중단',red,'#fbe6dc'
    if int(r['issued']):
        return '파지 이후 중단',red,'#fbe6dc'
    if r['failure']=='PLAN_APPROACH':
        return '접근 전 거부',dim,'#eaf0f5'
    return '관측·접근 중단',dim,'#eaf0f5'


def matrix():
    rows = read(OUT/'paired.csv')
    grid = {(r['seed'],r['mode']):r for r in rows}
    modes = json.loads((OUT/'protocol.json').read_bytes())['paired']
    fig,ax = plt.subplots(figsize=(12,11.9))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,12),ylim=(0,12))
    ax.set_axis_off()
    label(ax,.52,11.46,'같은 19개 장면에서 안착과 HOME까지 완료한 결과',20,ink,True,'left')
    label(ax,.52,10.99,'각 칸은 독립적인 MuJoCo 실행 1회   ·   제한 30초   ·   두 변경 조건은 운반 높이 +20 mm, 피치 0.26 rad',11.5,dim,False,'left')
    xs = [4.71,7.41,10.11]
    label(ax,.55,10.43,'장면 분류',12,dim,True,'left')
    label(ax,2.6,10.43,'시드',12,dim,True)
    for x,name in zip(xs,['기존 방식','X축 파지 + 상승','Y축 파지 + 상승']):
        label(ax,x,10.43,name,12,ink,True)
    y = 9.94
    for group,fixture,title in [('blocked',None,'기존 거부'),('retained',None,'기존 복구'),
                                ('pilot','narrow','신규 기본'),('pilot','bin','신규 근접'),('pilot','both','신규 변동')]:
        seeds = sorted({r['seed'] for r in rows if r['group']==group and (not fixture or r['fixture']==fixture)})
        for i,s in enumerate(seeds):
            if i==0:
                label(ax,.55,y,title,11,navy,True,'left')
            label(ax,2.6,y,s,10.7,ink)
            for x,m in zip(xs,modes):
                text,fg,bg = result(grid[s,m])
                ax.add_patch(FancyBboxPatch((x-1.28,y-.186),2.56,.372,boxstyle='round,pad=0,rounding_size=.06',
                                           facecolor=bg,edgecolor='none'))
                label(ax,x,y,text,10.4,fg,True)
            y -= .426
        ax.plot([.55,11.43],[y+.148]*2,color='#d1dde7',lw=1)
        y -= .14
    for name,group in [('기존 7건',False),('신규 12건',True)]:
        label(ax,.55,y,name,12,ink,True,'left')
        for x,m in zip(xs,modes):
            values = [int(r['recovered']) for r in rows if (r['group']=='pilot')==group and r['mode']==m]
            label(ax,x,y,f'{sum(values)} / {len(values)}',13,teal,True)
        y -= .418
    fig.savefig(OUT/'paired.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    shoulder(read(OUT/'shoulder.csv'))
    matrix()
