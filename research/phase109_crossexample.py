"""Render derived silhouettes of a real failure. Labels never enter the observation policy."""
from copy import copy
import json
from pathlib import Path
import sys
import numpy as np
from matplotlib.patches import Circle
from phase109_crossaudit import evaluate,pose,screen,ROOT,OUT,SPAN,prior
from phase109_firstplot import page,label,teal,red,ink,navy,dim,plt


def render(t,r,angle,points):
    d = copy(t.d)
    name = 'front' if angle=='front' else 'top'
    j = t.m.camera(name).id
    if isinstance(angle,int):
        origin,R = pose(angle)
        d.cam_xpos[j],d.cam_xmat[j] = origin,R.ravel()
    r.enable_segmentation_rendering()
    try:
        r.update_scene(d,camera=name,scene_option=t.opts)
        seg = r.render()
        ids = np.where(seg[...,1]==t.mj.mjtObj.mjOBJ_GEOM,seg[...,0],-1)
    finally:
        r.disable_segmentation_rendering()
    robot = (ids>=0)&(t.m.body_rootid[t.m.geom_bodyid[ids]]==t.m.body('base').id)
    plate = ids==t.m.geom('shade').id
    marks = [np.isin(ids,t.geoms[n]) for n in ('block','second_block')]
    h,w = ids.shape
    local = (np.c_[points,[.0145,.0145]]-d.cam_xpos[j])@d.cam_xmat[j].reshape(3,3)
    f = .5*h/np.tan(np.deg2rad(t.m.cam_fovy[j]/2))
    uv = local[:,:2]*[-f,f]/local[:,2,None]+[(w-1)/2,(h-1)/2]
    return robot,plate,marks,uv


def illustration(t,r,cells,first,final,points,info):
    fig,p = page('한 블록이 사라진 이유를 네 시점에서 확인하기',
        '6073048  ·  두 블록 중심 간격 75 mm  ·  정면 카메라 앞 고정 가림판 30 mm  ·  팔은 HOME에 정지')
    for j,(camera,title) in enumerate([('top','상단'),('front','정면'),(180,'반대편 180°'),(270,'측면 270°')]):
        x = .162+j*.225
        arm,plate,marks,uv = render(t,r,camera,points)
        cx,cy = uv.mean(axis=0)
        label(p,x,.764,title,13,ink,True)
        a = fig.add_axes((x-.106,.45,.212,.27))
        a.set_facecolor('#edf3f8')
        a.set(xticks=[],yticks=[],xlim=(cx-25,cx+25),ylim=(cy+17.5,cy-17.5),aspect='equal')
        a.spines[:].set_visible(False)
        for mask,color in zip((arm,plate,*marks),('#afc1d1','#7f94ab',red,teal)):
            if mask.any():
                a.contourf(mask.astype(float),[.5,1.5],colors=[color])
        for pos,mask,color in zip(uv,marks,(red,teal)):
            if not mask.any():
                a.add_patch(Circle(pos,5.3,edgecolor=color,fc='none',ls='--',lw=2))
        label(p,x,.417,'원래 블록  '+str(marks[0].sum())+' 픽셀',12,red,True)
        label(p,x,.363,'추가 블록  '+str(marks[1].sum())+' 픽셀',12,teal,True)
    label(p,.05,.283,'회색은 팔 또는 가림판이다. 점선은 해당 시점에서 보이지 않는 블록의 실제 중심 위치를 표시한다.',11,dim,False,'left')
    label(p,.05,.20,'블록 중심 후보가 남은 격자 수',13,ink,True,'left')
    for j,(name,n) in enumerate(zip(('상단 + 정면','270° 추가','90°까지 추가'),(cells,first,final))):
        x = .44+.212*j
        label(p,x,.21,name,11,dim)
        label(p,x,.155,f'{len(n):,}칸',15,navy,True)
    label(p,.05,.063,'14칸이 두 위치로 나뉘고 중심 간 거리 상한이 89.4 mm다. 28 mm 미만임을 확인할 수 없어 팔을 움직이기 전에 멈췄다.',11,ink,True,'left')
    fig.savefig(OUT/'example.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    item, = [x for x in json.loads((SPAN/'hidden.json').read_bytes()) if x['id']=='6073048-south-75-fixed-30']
    z,_,_=prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args,screen(args[0],30,True):
        row = evaluate(args,item,'previous',illustration)
        assert row['both_cells']==14 and round(row['both_upper_mm'],1)==89.4
