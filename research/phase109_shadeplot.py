"""Show simulated contours only. No original camera arrays or model input images exported."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from phase109_firstplot import page,label,ink,navy,teal,red,dim,plt
from phase109_shadealloc import OUT,ROOT,init,local_rig,initial,read,write

COLORS=['#e8f0f6','#718194',navy,'#6697bc','#b2814a','#8663ab',teal,'#c2d0d9']


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150)
    plt.close(fig)


def key(p,note):
    for j,txt in enumerate(('손목','집게 본체','카메라 마운트','가동 집게',note)):
        x=.086+.181*j
        p.add_patch(Rectangle((x,.165),.016,.023,fc=COLORS[j+2]))
        label(p,x+.024,.176,txt,11,ink,False,'left')


def contour(t,r,xy):
    from phase109_shadeprobe import mask
    from phase109_shadeouter import station
    with station(t,xy):
        r.enable_segmentation_rendering()
        try:
            r.update_scene(t.d,camera='top',scene_option=t.opts)
            seg=r.render()
        finally:
            r.disable_segmentation_rendering()
        body=np.where(seg[...,1]==t.mj.mjtObj.mjOBJ_GEOM,t.m.geom_bodyid[seg[...,0]],-1)
        c=t.d.cam(t.top)
        cube=t.d.body('block')
        potential=mask(dict(top=body,top_cal=np.r_[c.xpos,c.xmat,t.m.cam_fovy[t.top]]),
                       dict(block_pose=np.r_[cube.xpos,cube.xquat]))[0]
        return body,potential


def home_visibility(t,r):
    # At tick zero only, the pose is reproducible from the checked fixture.
    # No reconstruction of the arm after an intervening LOOK.
    source=read(OUT/'shaderepair/sensing.csv')
    initial_pixels=read(OUT/'shadeprobe/pixels.csv')
    results=[]
    for a in read(OUT/'shaderepair/trials.csv'):
        evidence=[x for x in source if x['original']==a['original'] and x['tick']=='0']
        if not any(x['kind']=='shade_confirm' for x in evidence):
            continue
        s=a['seed']
        assert initial(t,int(s))['initial']==a['initial']
        views=[(float(x['x']),float(x['y'])) for x in evidence
               if x['kind']=='shade_view' and x['status']=='visible']
        assert len(views)==2
        for i,xy in enumerate([(.13,0.),*views]):
            ids,m=contour(t,r,xy)
            projected,seen=int(m.sum()),int((ids==11).sum())
            if not i:
                assert any(x['seed']==s and x['tick']=='0' and float(x['shift_mm'])==0
                           and int(x['seen'])==seen and int(x['projected'])==projected
                           for x in initial_pixels)
            results.append(dict(seed=s,station=i,x_m=xy[0],y_m=xy[1],projected=projected,
                                seen=seen,hidden=projected-seen,done=a['recovered']))
    write(OUT/'home.csv',results)


def example():
    from phase109_book import bundle
    from io import BytesIO
    from zipfile import ZipFile
    import os
    here=Path.cwd()
    with TemporaryDirectory() as tmp:
        try:
            z,_,_=init(Path(tmp),ROOT/'.venv/so101-assets')
            with ZipFile(BytesIO(bundle('shadewide'))) as src:
                Path('posture.json').write_bytes(src.read('posture.json'))
            with local_rig(z,False) as (t,r,_,_):
                home_visibility(t,r)
                initial(t,6211040)
                panels=[contour(t,r,xy) for xy in ((.13,0),(.13,.14),(-.09,.34))]
        finally:
            os.chdir(here)
    fig,p=page('손목 아래의 블록은 어디서 보일까',
        '6211040  ·  카메라 높이 870 mm  ·  같은 HOME 자세에서 시점만 바꾼 MuJoCo 재현  ·  빨간 선은 블록의 예상 윤곽')
    for j,((body,m),name) in enumerate(zip(panels,['기존 상단','옆으로 140 mm','바깥 경사 시점'])):
        y,x=np.nonzero(m)
        x,y=np.mean(x),np.mean(y)
        center=.187+.313*j
        ax=fig.add_axes([center-.14,.333,.28,.389])
        ax.set_axis_off()
        ix=np.zeros_like(body)
        for n,k in enumerate((4,5,6,7,8,11,14),1):
            ix[body==k]=n
        ax.imshow(ix,cmap=ListedColormap(COLORS),vmin=0,vmax=len(COLORS)-1,interpolation='nearest')
        ax.contour(m.astype(float),levels=[.5],colors=['#ff503c'],linewidths=[2.4])
        ax.set(xlim=(x-20,x+20),ylim=(y+16,y-16))
        label(p,center,.767,name,14,ink,True)
        seen=(body==11).sum()
        if j==0:
            assert [int((m&(body==i)).sum()) for i in (5,6,7)]==[56,4,4]
        label(p,center,.276,f'{seen} / {m.sum()} px 노출',14,teal if seen==m.sum() else red,True)
    key(p,"보이는 블록")
    label(p,.048,.074,'시점별 예상 면적은 원근에 따라 달라진다. 전체 윤곽이 보인 뒤에도 주변 가림과 통 확인 등 나머지 검사를 통과해야 한다.',11,dim,False,'left')
    save(fig,'shadow')


def chart():
    data=read(OUT/'causes.csv')
    rows=[r for r in data if r['visibility']=='never_full']
    results={r['seed']:r for r in read(OUT/'paired.csv')}
    fig,p=page('모든 관측에서 블록이 일부라도 가려진 11건',
        '막대는 가려진 픽셀 중 각 부품의 비중  ·  오른쪽은 재관측을 추가한 전체 작업 결과  ·  같은 장면의 반복 관측 포함')
    for x,name in [(.098,'장면'),(.412,'어떤 부품이 가렸나'),(.724,'가림 / 예상 (px)'),(.883,'결과')]:
        label(p,x,.762,name,11,dim,True)
    for i,r in enumerate(sorted(rows,key=lambda r:int(r['seen'])/int(r['projected']))):
        y=.716-.046*i
        label(p,.098,y,r['seed'],11,ink,True)
        x=.17
        for k,color in zip(('wrist','gripper','mount','jaw'),COLORS[2:6]):
            w=.48*int(r['hidden_'+k])/int(r['hidden'])
            p.add_patch(Rectangle((x,y-.012),w,.024,fc=color))
            x+=w
        label(p,.724,y,r['hidden']+' / '+r['projected'],11,ink)
        a=results[r['seed']]
        done=a['new_recovered']=='1'
        note='안착·복귀' if done else '선택 후 중단' if a['new_selected']=='1' else '선택 전 중단'
        label(p,.883,y,note,11,teal if done else dim,done)
    key(p,"안착·복귀")
    label(p,.048,.078,'가림 픽셀은 앞에 있는 물체의 ID와 깊이를 대조했다. 진단용 정답은 제어기에 전달하지 않았다.',11,dim,False,'left')
    save(fig,'parts')


if __name__=='__main__':
    example_only='--example' in sys.argv
    example()
    if not example_only:
        chart()
