"""Rebuild figures from checked summary tables only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from phase10_k5_cpu import FIG, OUT, read
from phase10_k5_stats import OLD, NEW, GROUPS, crosscheck

NAMES={'all':'All','narrow':'Reference','cube':'Cube','bin':'Bin','both':'Both'}
COLORS={'K5':'#02766d','Depth':'#263658','K3':'#b64c29'}
LABEL={'K5':'Whole 5×5','Depth':'Depth','K3':'Whole 3×3'}


def finish(fig,name):
    FIG.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',dpi=250)
    plt.close(fig)


def draw():
    data=crosscheck()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#99a4ac','text.color':'#1d2c42','font.size':9,
                         'axes.titleweight':'bold','axes.titlepad':12,'axes.axisbelow':True})
    labels=['First bin','Target','Grasp','Lift','Recheck','Carry','Place','Home','Strict']
    fields=['initial_clear','select_ok','gate','lift','reconfirmed','transfer','physical','home','strict_complete']
    fig,axes=plt.subplots(2,1,figsize=(8.3,5.8),layout='constrained')
    for ax,part,title in zip(axes,(OLD,NEW),('A   Prior layouts · post hoc','B   New layouts · confirmation')):
        runs=[r for r in data['stages'] if r['cohort']==part]
        x=np.arange(len(labels))
        for i,s in enumerate(runs):
            m=s['method']
            y=[s[k] for k in fields]
            bars=ax.bar(x+(i-(len(runs)-1)/2)*.257,y,width=.225,label=LABEL[m],color=COLORS[m])
            ax.bar_label(bars,fontsize=7,padding=2)
        ax.set(xticks=x,xticklabels=labels,ylim=(0,126),yticks=[0,30,60,90,120],ylabel='Successes / 120')
        ax.set_title(title,loc='left')
        ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=8)
    finish(fig,'stages')
    contrasts=read(OUT/'contrasts.csv')
    cases=[r for r in contrasts if r['metric']=='complete' and (
        r['cohort']==NEW or r['group']=='all' and r['challenger']=='K5')]
    fig,ax=plt.subplots(figsize=(7.8,3.8),layout='constrained')
    ax.axvline(0,color='#4d5868',lw=1,ls='--')
    ax.set_title('Completion difference from paired layouts',loc='left')
    labels=[]
    for i,r in enumerate(cases):
        name=LABEL[r['baseline']]
        labels.append(('Prior   /   vs '+name) if r['cohort']==OLD else 'New   /   '+NAMES[r['group']])
        v,l,h=[float(r[k])*100 for k in ('delta','low','high')]
        color=COLORS['Depth' if r['cohort']==OLD else 'K5']
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',color=color,capsize=3,ms=5)
        ax.text(1.02,i,f"{v:+.1f}  [{l:+.1f}, {h:+.1f}]",transform=ax.get_yaxis_transform(),va='center',fontsize=8)
    ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.4,-.6),
           xlabel='Whole 5×5 minus comparator (percentage points, 95% CI)')
    ax.grid(axis='x',alpha=.2)
    ax.axhline(1.5,lw=.7,color='#a0a9b9')
    ax.text(1.02,1.03,'New comparator = depth',transform=ax.transAxes,fontsize=8)
    finish(fig,'paired')
    rows=sorted(read(OUT/'recovery14.csv'),key=lambda r:(r['K3_terminal'],r['seed']))
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(8,4.6),layout='constrained')
    for ax,m in zip(axes,['K3','K5']):
        keys=['initial_clear','select_ok','gate','hold','reconfirmed','transfer','complete']
        z=np.array([[int(r[m+'_'+k] or 0) for k in keys] for r in rows])
        ax.imshow(z,cmap=matplotlib.colors.ListedColormap(['#eef1f5',COLORS[m]]),aspect='auto',vmin=0,vmax=1)
        ax.set(xticks=range(7),xticklabels=['Bin','Target','Grip','Hold','Bin 2','Carry','Done'],
               yticks=range(len(rows)),yticklabels=[x['seed']+'   '+x['K3_terminal'] for x in rows])
        ax.tick_params(length=0,labelsize=8,pad=4)
        ax.set_title(LABEL[m],loc='left')
        for i in range(len(rows)-1):
            ax.axhline(i+.5,color='white',lw=1.5)
    fig.supxlabel('Prior depth successes lost under 3×3. Filled = passed, gray = failed or not reached.',fontsize=9)
    finish(fig,'recovery')


if __name__=='__main__':
    draw()
