"""Frozen lift audit. Oracle pixels only after the planner decision."""
from copy import copy
from collections import Counter
import json
from time import sleep
from unittest.mock import patch
import numpy as np
import torch
import phase09_place as place
from phase09_range_layout import START, scene
from phase09_range import measure, rig, parallel, h, Stop
from phase09_sight_task import Sight, view
from phase09_payload_cloud import held, regions, bins
from phase09_carry_plan import gap


def labels(t,r,cam):
    import mujoco as mj
    d = copy(t.d)
    d.cam_xpos[t.top] = cam.origin
    d.cam_xmat[t.top] = cam.rotation.ravel()
    r.update_scene(d,camera="top",scene_option=t.opts)
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    try:
        r.update_scene(d,camera="top",scene_option=t.opts)
        seg = r.render().copy()
    finally:
        r.disable_segmentation_rendering()
    ids = np.where(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM),seg[...,0],-1)
    return rgb,ids


def audit(agent,packet,pl,key,status):
    t = agent.t
    z,cam = packet[0]["top"]
    xyz,blank,fg = bins.cloud(packet)
    rgb,ids = labels(t,agent.r,cam)
    block = t.d.body("block")
    center,rot,half = held(pl)
    _,c,e,_ = pl.boxes(pl.state.q)
    g = gap(c,e,pl.centers,pl.sizes)
    g[:-1] -= pl.pad_margin
    g[-1] -= pl.payload_margin
    owner = lambda k: t.m.body(t.m.geom_bodyid[k]).name if k>=0 else "background"
    components = np.zeros_like(ids)
    candidates = list(regions(packet,pl.bin))
    assert len(candidates)==len(pl.obstacles)
    base = dict(seed=agent.seed,camera=key,selected=agent.readings[-1]["selected"],
                stamp=agent.sim,status=status,count=len(candidates),min_mm=1000*g.min(),
                fk_mm=1000*np.linalg.norm(center-block.xpos))
    agent.views.append(base)
    for j,(region,pts,(xy,r,height)) in enumerate(candidates,1):
        components[region] = j
        counts = Counter(owner(k) for k in ids[region])
        def name(i):
            return "payload" if i==len(pl.robot) else pl.p.m.body(pl.p.m.geom_bodyid[pl.robot[i]]).name
        first = np.where(g[:,j]<=0)[0]
        # Distance to the known 28 mm box surface, scoring only.
        surf = np.max(abs((pts-block.xpos)@block.xmat.reshape(3,3)),axis=1)-.014
        residual = abs((pts-center)@rot)-half
        agent.parts.append(dict(base,component=j,n=len(pts),sources=json.dumps(counts),
            cube_fraction=counts["block"]/len(pts),x=xy[0],y=xy[1],z=height,rx=r[0],ry=r[1],
            xy_mm=1000*np.linalg.norm(xy-block.xpos[:2]),surface95_mm=1000*np.percentile(abs(surf),95),
            max_out_mm=1000*residual.max(),surface_max_mm=1000*abs(residual.max(1)).max(),
            first=name(first[0]) if len(first) else "",nearest=name(g[:,j].argmin()),
            first_s=0 if len(first) else None,clear_mm=1000*g[:,j].min(),
            raw_mm=1000*gap(c,e,pl.centers[[j]],pl.sizes[[j]]-[.016,.016,0]).min()))
    np.savez_compressed(h.OUT/f"id_{agent.seed}_{key}.npz",rgb=rgb,z=z,ref=packet[1]["top"],
        ids=ids,fg=fg,components=components,xyz=xyz.astype("f"),origin=cam.origin,
        rotation=cam.rotation,center=center,R=rot,half=half,q=pl.state.q,
        labels=np.array([owner(i) for i in range(t.m.ngeom)]))


class Audit(Sight):
    def transport(self,plan):
        self.go("PLAN_TRANSPORT")
        start = self.t.d.qpos.copy()
        packs = view.acquire(self.t,self.r,self.seed,401+self.c.retries["VERIFY_DESTINATION"],view.SETS["TSS"])
        boxes = place.boxes
        for key,(packet,*_) in packs.items():
            with patch.object(place,"boxes",lambda _,b: boxes(packet,b)):
                pl,_,status = plan("B")
            if pl is not None:
                audit(self,packet,pl,key,status)
            assert np.array_equal(start,self.t.d.qpos)
        raise Stop("diagnostic_only")


def worker(index):
    torch.set_num_threads(1)
    sleep(.5*index)
    rows,views,parts = [],[],[]
    with rig() as args:
        if index==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,numpy=np.__version__)))
        for s in range(3151000+index,3151012,3):
            with patch.dict(START,oA=3151000):
                layout = scene("oA",s)
            a = Audit(args,s,"E")
            a.views,a.parts = views,parts
            row,_ = measure(a,layout,"audit","E")
            rows.append(row)
    return rows,views,parts


if __name__=="__main__":
    parallel(worker,("trials","views","parts"))
