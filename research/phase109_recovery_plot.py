"""Regenerate the Korean stage matrix and HOME/ROI controls from public numerical ledgers."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
import numpy as np
from phase109_recovery_score import OUT, TRACKS, read

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-'
ink, dim, teal, navy, red = '#162c45','#50677a','#057a72','#254e73','#ae4323'


def label(ax,x,y,s,size=12,color=ink,bold=False,ha='center'):
    fp = FontProperties(fname=FONT+('Bold' if bold else 'Regular')+'.ttc')
    ax.text(x,y,s,fontsize=size,color=color,ha=ha,va='center',fontproperties=fp)


def panel(ax,x,y,s,fg=ink,bg='#e6edf4',w=.96):
    ax.add_patch(FancyBboxPatch((x-w/2,y-.30),w,.60,boxstyle='round,pad=0,rounding_size=.08',
                                edgecolor='none',facecolor=bg))
    label(ax,x,y,s,11,fg,True)


def setup(title,sub):
    fig,ax = plt.subplots(figsize=(13.6,7.1))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,12.8),ylim=(0,8))
    ax.set_axis_off()
    label(ax,.43,7.47,title,21,ink,True,'left')
    label(ax,.43,6.97,sub,12,dim,False,'left')
    return fig, ax


def matrix():
    rows = read(OUT/'paired.csv')
    final = {r['track']:r for r in rows if r['arm']==rows[-1]['arm']}
    n = sum(int(x['recovered']) for x in final.values())
    fig,ax = setup(f'거부됐던 7건 중 {n}건이 안착과 HOME을 모두 완료',
           'MuJoCo  ·  동일 초기 상태  ·  30초 제한  ·  관측부터 재실행한 최종 조건')
    keys = ['n_T2','n_T4','plan','hold','transfer','verified','home','recovered']
    names = ['운반 예측','복귀 예측','접근 승인','파지 유지','운반 도착','안착 확인','HOME','Strict']
    xs = 2.68+np.arange(len(keys))*1.04
    label(ax,.44,6.3,'장면',12,dim,True,'left')
    label(ax,11.6,6.3,'마지막 결과',12,dim,True)
    for x,name in zip(xs,names):
        label(ax,x,6.3,name,11,dim,True)
    for j,t in enumerate(TRACKS):
        r = final[t]
        y = 5.77-j*.69
        label(ax,.44,y,t[:-2],11,ink,False,'left')
        failed = False
        for k,x in zip(keys,xs):
            ok = int(r[k])>0
            if ok:
                panel(ax,x,y,'통과','white',navy if k.startswith('n_') else teal)
            elif not failed:
                panel(ax,x,y,'중단',red,'#fee7de')
                failed = True
            else:
                panel(ax,x,y,'—',dim,'#f1f4f7')
        reason = {'VERIFY_FREE_SPACE':'빈 공간 확인','PLAN_APPROACH':'접근 검사',
                  'RETURN_HOME':'복귀 중단','VERIFY_PLACEMENT':'안착 판정',
                  'PLAN_TRANSPORT':'운반 재검사','RELEASE':'해제 검사',
                  'RETRACT':'후퇴 검사','VERIFY_DESTINATION':'목적지 확인',
                  'PLACE':'배치 중단','TRANSPORT':'운반 중단'}.get(r['failure'], '완료' if not failed else '안전 정지')
        if not int(r['n_T2']): reason = '운반 여유 부족'
        if r['reason']=='horizon': reason = '30초 초과'
        label(ax,11.6,y,reason,11,red if failed else teal,True)
    label(ax,.44,.81,'사전 경로 검사는 하나 이상의 통과 후보가 있는 장면을 표시합니다. 안착 확인은 제어기의 판정입니다.',11,dim,False,'left')
    label(ax,.44,.42,'Strict는 물리 채점과 HOME 정지까지 포함합니다. 대시는 앞 단계 중단으로 도달하지 못한 항목입니다.',11,dim,False,'left')
    fig.savefig(OUT/'recovery.png',dpi=165)
    plt.close(fig)


def endpoints():
    data = read(OUT/'endpoints.csv')
    fig,ax = setup('우회가 가능한지 판단하기 전에 HOME 목표 자세를 검사',
                   '별도 고정식 작업대  ·  원래 거부 7건과 분리  ·  음수는 요구 안전 거리 미달')
    labels = {'clear':'장애물 없음','inner':'복귀 지점의 벽','sealed':'통로 봉쇄'}
    label(ax,.44,6.1,'장면',12,dim,True,'left')
    label(ax,5.86,6.1,'고정 HOME의 안전 여유 (mm)',12,dim,True)
    label(ax,10.99,6.1,'벽에 닿은 표본',12,dim,True)
    x0 = 5.43
    ax.plot([x0,x0],[2.09,5.64],color=ink,lw=1)
    for j,r in enumerate(data):
        y = 5.04-1.2*j
        value = float(r['home_mm'])
        color = red if value<0 else teal
        label(ax,.44,y,labels[r['case']],13,ink,True,'left')
        ax.barh(y,value*.042,left=x0,color=color,height=.54)
        label(ax,x0+value*.042+.12*np.sign(value),y,f'{value:+.1f}',12,color,True,'left' if value>0 else 'right')
        panel(ax,10.99,y,r['contacts']+' / '+r['sampled'],color,'#fee7de' if value<0 else '#d9f2ea',1.62)
    label(ax,.44,1.34,'각 관절에서 기준값과 ±0.01 rad를 조합해 729개 자세를 검사했습니다. 실제 접촉은 별도 복제 장면에서 채점했습니다.',11,dim,False,'left')
    label(ax,.44,.88,'벽이 복귀 지점을 막은 장면에서는 물체를 안착시켰지만 HOME까지 완료하지 못했습니다.',11,dim,False,'left')
    label(ax,.44,.42,'표본 검사는 연속적인 허용 범위 전체에 대한 증명이 아닙니다.',11,dim,False,'left')
    fig.savefig(OUT/'home.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    matrix()
    endpoints()
