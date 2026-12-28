"""Local MuJoCo checks for paired extrinsics, invalid calibration and rollback on stop."""
from pathlib import Path
import io
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import numpy as np
from phase109_book import bundle
from phase109_collect import ROOT,init,local_rig
from phase109_sim import initial
from phase109_shadealloc import OUT
from phase109_recovery_score import write


def run(tmp):
    z,_,_=init(Path(tmp),ROOT/'.venv/so101-assets')
    with ZipFile(io.BytesIO(bundle('simshade',dict(start=6241000,count=1)))) as f:
        f.extract('posture.json')
    from phase109_shadepair import Pair,INNER,OUTER,station,calibrated
    from phase109_shadeouter import axes
    from phase109_shade import frozen,Stop,Span
    assert Pair.confirm is Span.confirm
    from types import SimpleNamespace as NS
    p=NS(audit=[])
    assert len(list(Pair.positions(p)))==16
    pts=set(INNER+OUTER)
    for x,y in INNER+OUTER:
        p.audit=[dict(kind='shade_view',status='visible',x=x,y=y)]
        locations=list(Pair.positions(p))
        assert len(set(locations))==20
        for xy in locations[-4:]:
            assert abs(np.linalg.norm(np.subtract(xy,[x,y]))-.06)<1e-10
        pts.update(locations)
    a=NS(tape=NS(steps=10),s=NS(latched=False),robot=lambda:([0],[0],[0]))
    frozen(a,10,([0],[0],[0]))
    for tick,state,latch in [(9,0,False),(10,1,False),(10,0,True)]:
        a.s.latched=latch
        try:
            frozen(a,tick,([state],[0],[0]))
        except Stop as e:
            assert str(e)=='shade_stale'
        else: raise AssertionError
    assert len(pts)==80
    with local_rig(z,False) as (t,r,_,_):
        initial(t,6211040)
        orig=(t.d.qpos.copy(),t.d.qvel.copy(),t.m.cam_pos.copy(),t.m.cam_quat.copy(),t.background.m.cam_quat.copy(),t.background.m.cam_pos.copy())
        results=[]
        for xy in sorted(pts):
            try:
                with station(t,xy):
                    packet=t.snapshot(r,6211040,180)
                    assert calibrated(packet,xy)
                    assert not calibrated(packet,(xy[0]+.003,xy[1]))
                    assert np.allclose(t.background.blank.cam(t.top).xmat.reshape(3,3),axes(xy))
                    assert np.allclose(t.background.blank.cam(t.top).xpos,np.r_[xy,.87])
                    raise Stop('test')
            except Stop as e:
                assert str(e)=='test'
            current=(t.d.qpos,t.d.qvel,t.m.cam_pos,t.m.cam_quat,t.background.m.cam_quat,t.background.m.cam_pos)
            assert all(np.array_equal(a,b) for a,b in zip(orig,current))
            assert t.d.time==0
            results.append(dict(x_m=xy[0],y_m=xy[1],reference_matched=1,wrong_calibration_refused=1,restored=1,commands=0))
        write(OUT/'stations.csv',results)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(tmp)
