"""Re-render one diagnostic fixture. Only contours and measured counts go in the figure."""
from pathlib import Path
import sys
import numpy as np

from phase109_spanblind import cases,sample,screen,prior,ROOT,OUT
from phase109_spanplot import page,label,finish,red,teal,navy,dim,ink


def silhouettes(t,r):
    blocks = [t.label(r,name,'front') for name in ('block','second_block')]
    r.enable_segmentation_rendering()
    try:
        r.update_scene(t.d,camera='front',scene_option=t.opts)
        ids = r.render()
        plate = (ids[...,0]==t.m.geom('shade').id)&(ids[...,1]==t.mj.mjtObj.mjOBJ_GEOM)
    finally:
        r.disable_segmentation_rendering()
    return *blocks,plate


def draw(args):
    t,r,_,_ = args
    anchor = '6073048-south-75'
    items = {x['id']:x for x in cases()}
    ledger = {r['id']:r for r in prior.read(OUT/'blind.csv')}
    fig,p = page('같은 가림판이 기준 영상에도 들어가면',
         '6073048  ·  두 블록의 중심 간격 75 mm  ·  원래 블록은 세 조건 모두 상단 카메라에서 팔에 가려져 있다.')
    for j,(key,title) in enumerate([('open-0','가림판 없음'),('fixed-30','기준 영상에도 있는 가림판'),
                                     ('new-30','촬영 때만 있는 가림판')]):
        item = items[anchor+'-'+key]
        with screen(t,item['width'],item['background']=='fixed'):
            info,(live,refs) = sample(args,item)
            first,other,plate = silhouettes(t,r)
        assert info['top_block']==0 and info['front_block']==first.sum()
        assert abs(float(ledger[item['id']]['diameter_mm'])-info['diameter_mm'])<1e-6
        foreground = refs['front']-live['front'][0]>.002
        if j==0:
            ys,xs = np.nonzero(first|other)
            cx,cy = (min(xs)+max(xs))/2,(min(ys)+max(ys))/2
            original = first
        x = .191+j*.31
        label(p,x,.766,title,12,ink,True)
        for y,sets in ((.485,[(plate,'#98aabc'),(first,red),(other,teal)]),(.196,[(foreground,navy)])):
            ax = fig.add_axes([x-.139,y,.278,.24])
            ax.set(xlim=(cx-32,cx+32),ylim=(cy+15,cy-15),aspect='equal',xticks=[],yticks=[])
            ax.set_facecolor('#edf3f8')
            ax.spines[:].set_visible(False)
            for mark,color in sets:
                if mark.any():
                    ax.contourf(mark.astype(float),[.5,1.5],colors=[color])
            if j and y>.45:
                ax.contour(original.astype(float),[.5],colors=[red],linestyles='--',linewidths=1.5)
        label(p,x,.459,f"정면에서 보인 원래 블록  {first.sum()} 픽셀",11,dim,True)
        label(p,x,.155,f"전체 전경 지름  {info['diameter_mm']:.1f} mm",12,navy,True)
    label(p,.05,.09,'위는 정면의 물체 윤곽이다. 붉은색은 원래 블록, 점선은 가려진 위치, 청록은 추가 블록, 회색은 가림판이다.',11,dim,False,'left')
    label(p,.05,.042,'아래는 같은 부분에서 기준보다 2 mm 넘게 가까운 점이다. 지름은 통을 제외한 정면과 상단의 모든 점을 합쳐 계산했다.',11,dim,False,'left')
    finish(fig,'example')


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        draw(args)
