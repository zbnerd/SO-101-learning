"""Post-run visibility check on isolated MuJoCo copies. Never imported by a controller."""
from pathlib import Path
import sys
import numpy as np
from phase109_viewlook import run
from phase109_viewgrid import OUT,FIRST,read,write,ROOT,init,local_rig
from phase109_failure_views import masks


def observe(args,item,pair):
    from phase09_gates_probe import frame_truth
    from phase09_gates_control import view,aligned
    rows,panels = [],[]
    def capture(t,r,scene,seed,stage,base):
        views = [base] if stage=='before' else [int(pair['y1_mm']),int(pair['y2_mm'])]
        for offset in views:
            with view.shift(t,offset/1000-float(t.m.cam_pos[t.top,1])):
                assert aligned(t.snapshot(r,seed,0),offset/1000)
                for f in ([2] if stage=='before' else range(80,85)):
                    data = masks(t,r,scene,seed,f)
                    rows.extend(dict(x,stage=stage,pan=float(t.d.qpos[t.qa[0]])) for x in data)
                ids,labels = frame_truth(t,r,scene)
                m = t.m
                robot = (ids>=0)&(m.body_rootid[m.geom_bodyid[ids]]==m.body('base').id)
                panels.append((seed,offset,robot,labels))
    result = run(args,item,float(pair['goal_rad']),True,capture)
    assert result['steps']==int(pair['look_ticks'])
    assert abs(result['min_mm']-float(pair['min_mm']))<1e-6
    return rows,panels


def plot(groups):
    from phase109_firstplot import page,label,ink,teal,navy,red,dim,plt
    fig,paper = page('같은 통과 블록을 두 카메라에서 다시 확인',
                     'MuJoCo 사후 진단   ·   회색은 로봇, 청록은 통, 주황은 블록, 빨간색은 로봇에 가려진 부분')
    for j,s in enumerate(('시야 변경 전','첫 번째 확인 시점','두 번째 확인 시점')):
        label(paper,.282+j*.256,.785,s,12,navy,True)
    for i,(pair,panels) in enumerate(groups):
        y = .516-.323*i
        label(paper,.09,y+.15,pair['seed'],13,ink,True)
        label(paper,.09,y+.095,f"{float(pair['goal_rad']):+.2f} rad",11,dim)
        for j,(seed,offset,robot,labels) in enumerate(panels):
            x = .282+j*.256
            ax = fig.add_axes([x-.113,y,.226,.235])
            ys,xs = np.nonzero(labels['block'][1]|labels['round_bin'][1])
            midx,midy = (xs.max()+xs.min())/2,(ys.max()+ys.min())/2
            ax.set(xlim=(midx-80,midx+80),ylim=(midy+54,midy-54),aspect='equal')
            ax.set_facecolor('#f0f5fa')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            # Schematic silhouettes in native camera pixels, no saved source images.
            for layer,color in [(robot,'#a6b4c3'),(labels['round_bin'][0],teal),(labels['block'][0],'#f49d38')]:
                ax.contourf(layer.astype(float),[.5,1.5],colors=[color])
            for visible,full,frac in labels.values():
                if frac>0:
                    ax.contourf((full&~visible).astype(float),[.5,1.5],colors=[red])
            label(paper,x,y-.034,f'Y {offset:+d} mm    ·    통 {100*labels["round_bin"][2]:.1f}%   블록 {100*labels["block"][2]:.1f}%',10,dim)
    label(paper,.05,.068,'비율은 로봇에 가려진 면적입니다. 정답 마스크는 채점에만 사용했고, 실제 제어는 깊이 영상과 기존 검출기로 판단했습니다.',11,dim,False,'left')
    fig.savefig(OUT/'visibility.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    focus = {x['seed']:x for x in read(OUT/'paired.csv') if x['confirmed']=='1'}
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    records,images = [],[]
    with local_rig(z,False) as args:
        for item in read(FIRST/'first19.csv')+read(OUT/'viewbase/trials.csv'):
            if item['seed'] in focus:
                pair = focus[item['seed']]
                rows,panels = observe(args,item,pair)
                records.extend(rows)
                if pair['cohort']=='focus':
                    images.append((pair,panels))
    write(OUT/'visibility.csv',records)
    assert len(images)==2 and len(records)==22*len(focus)
    plot(images)
