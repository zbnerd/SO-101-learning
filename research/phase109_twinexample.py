"""Reconstruct a diagnostic example from placement and calibration. Publish contours only."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from matplotlib.patches import Circle

from phase109_twinalloc import prior,OUT,ROOT
from phase109_twinplot import finish,page,label,teal,red,navy,ink,dim
from phase109_glimpsefront import outside


def draw(args):
    from phase09_gates_probe import layout,cam,ortho,hide_robot
    from phase09_gates_control import view
    t,r,_,_ = args
    grid = {x['id']:x for x in prior.read(OUT/'grid.csv')}
    oracle = {x['id']:x for x in prior.read(OUT/'oracle.csv')}
    fig,p = page('위에서 가린 두 블록을 정면 깊이로 확인하기',
                 '6073048에 같은 블록을 추가한 세 배치   ·   위는 중앙 상단 카메라의 윤곽, 아래는 정면 깊이점의 수평 위치')
    for j,(key,title) in enumerate([('north-30','둘 다 완전히 가려짐'),('north-45','추가 블록 일부만 보임'),
                                    ('south-75','추가 블록만 보임')]):
        anchor = '6073048-'+key
        obs = oracle[anchor]
        item = grid[anchor]
        s = int(item['seed'])
        scene = layout(item)
        t.configure(s,False)
        t.place([*scene.props(cam.scene.prop),cam.scene.prop('second_block',[float(item['x']),float(item['y'])],0)])
        frame = ortho(t,r)
        with hide_robot(t):
            clear = ortho(t,r)
        robot = (frame>=0)&(t.m.body_rootid[t.m.geom_bodyid[frame]]==t.m.body('base').id)
        marks = tuple(np.isin(clear,t.geoms[n]) for n in ('block','second_block'))
        ys,xs = np.nonzero(marks[0]|marks[1])
        cx,cy = (min(xs)+max(xs))/2,(min(ys)+max(ys))/2
        x = .19+j*.31
        label(p,x,.765,title+'  ·  '+item['distance']+' mm',12,ink,True)
        ax = fig.add_axes([x-.125,.47,.25,.25])
        ax.set(xlim=(cx-31,cx+31),ylim=(cy+17,cy-17),aspect='equal')
        ax.set_facecolor('#eef5f9')
        ax.contourf(robot.astype(float),[.5,1.5],colors=['#a4b4c6'])
        for mark in marks:
            ax.contourf((mark & robot).astype(float),[.5,1.5],colors=[red])
            ax.contourf((mark & ~robot).astype(float),[.5,1.5],colors=[teal])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        sample = prior.stationary(t,r,s)
        assert obs['camera']==sample['selected']
        packet = view.acquire(t,r,s,0,view.SETS['TSS'])[sample['selected']][0]
        front,_ = outside(packet,np.array([sample['x'],sample['y']]))
        xy = front[:,:2]*1000
        distances = cdist(xy,xy)
        i,k = np.unravel_index(distances.argmax(),distances.shape)
        assert abs(distances[i,k]-float(obs['front_diameter']))<1e-6
        midpoint = (xy[i]+xy[k])/2
        ax = fig.add_axes([x-.125,.161,.25,.25])
        ax.set(xlim=(midpoint[1]-112,midpoint[1]+112),ylim=(midpoint[0]-61,midpoint[0]+61),
               aspect='equal',xticks=[],yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_facecolor('#f2f6fa')
        ax.scatter(xy[:,1],xy[:,0],s=10,c=navy,alpha=.7,linewidths=0)
        ax.add_patch(Circle(midpoint[::-1],24,fill=False,color=teal,ls='--',lw=1.7))
        ax.plot(xy[[i,k],1],xy[[i,k],0],'-o',lw=1.6,ms=5,color=red)
        label(p,x,.124,f"최대 점간 거리  {distances[i,k]:.1f} mm",12,navy,True)
    label(p,.05,.054,'회색은 팔, 붉은 영역은 가려진 부분, 청록은 보이는 부분이다. 아래 점선 원의 지름은 48 mm이며 중앙에 놓아도 두 끝점을 모두 담을 수 없다.',10,dim,False,'left')
    finish(fig,'example')


if __name__=='__main__':
    z,_,_=prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        draw(args)
