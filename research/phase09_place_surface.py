"""Held-out stationary depth fixtures, isolated from the locked continuous task."""
import numpy as np
from phase09_place_task import h,bins,scan,rig


def surface(views,prior,width):
    xyz=scan.seated(views,prior,width)
    if xyz is None:
        return None,0
    # A horizontal slice through a vertical face is not evidence of a top surface.
    points=np.vstack(views)
    near=np.linalg.norm(points[:,:2]-xyz[:2],axis=1)<width*.65
    above=near&(points[:,2]>prior.floor+width+.002)&(points[:,2]<prior.height+.014)
    count=int(above.sum())
    return (None if count>=3 else xyz),count


def main():
    rows=[]
    with rig() as (t,r,p,model):
        for seed in range(2631000,2631008):
            kind=("round_bin","square_bin")[seed%2]
            t.configure(seed,False)
            setup=bins.layout(seed,kind)
            t.place(setup)
            _,(prior,why)=bins.observe(t,r,seed,0)
            if prior is None or why!="clear":
                rows.append(dict(seed=seed,reason=why))
                continue
            for yaw in (0.,.6):
                for i,gap in enumerate((0.,.5,1.5,3.,8.,18.)):
                    # Pure image challenge. Pose specified before the first frame, no motion.
                    t.configure(seed,False)
                    cube,dest=bins.layout(seed,kind)
                    cube.update(xy=dest["xy"],angle=yaw)
                    t.place([cube,dest])
                    t.d.joint("block_free").qpos[2]=.018+gap/1000
                    t.mj.mj_forward(t.m,t.d)
                    clouds=scan.depths(t,r,seed,i+80)
                    old=scan.seated(clouds,prior,.028)
                    improved,n=surface(clouds,prior,.028)
                    rows.append(dict(seed=seed,kind=kind,angle=yaw,gap_mm=gap,truth=int(gap==0.),
                                     slice_only=int(old is not None),surface=int(improved is not None),
                                     above=n))
    h.write("surface.csv",rows)
