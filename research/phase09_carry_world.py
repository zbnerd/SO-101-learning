"""Independent fixture creation and labels for path preflight. No motion in the source scene."""
from copy import copy
from pathlib import Path
import os
import xml.etree.ElementTree as ET

import numpy as np
from phase09_lift import cam,h

# Static external objects, full side lengths. No robot or cube is attached to a fixture.
WALLS = {"low":(.043,.031,.029), "high":(.038,.032,.135),
         "blocked":(.080,.030,.128), "left":(.143,.032,.15),
         "right":(.116,.032,.15), "over":(.260,.026,.072),
         "barrier":(.690,.032,.445)}
CASES = ("clear",*WALLS,"far","changed")


def model_with_walls(mj):
    # Rebuild from the same XML and append static bodies without adding dynamic DoFs.
    source=cam.scene.cat.build(mj)
    path=Path(f"/kaggle/temp/carry_fixture_{os.getpid()}.xml")
    mj.mj_saveLastXML(str(path),source)
    tree=ET.parse(path).getroot()
    folder=next(h.INPUT.rglob("scene_check.json")).with_name("sim_assets")
    tree.find("compiler").set("meshdir",str(folder/"robotstudio_so101/assets"))
    for i,(name,dims) in enumerate(WALLS.items()):
        body=ET.SubElement(tree.find("worldbody"),"body",name="wall_"+name,pos=f"-7 {-i-5} 0")
        ET.SubElement(body,"geom",type="box",name="panel_"+name,rgba=".8 .17 .23 1",
                      size=" ".join(str(x/2) for x in dims))
    return mj.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))


def branch(t,template,case,kind,seed):
    """Fork after hold. Scenario changes are exogenous, before the new camera sample."""
    other=copy(t)
    mj=t.mj
    m=other.m=copy(template)
    m.opt.enableflags=t.m.opt.enableflags
    m.body_pos[:t.m.nbody]=t.m.body_pos
    m.body_quat[:t.m.nbody]=t.m.body_quat
    m.geom_matid[:t.m.ngeom]=t.m.geom_matid
    m.mat_rgba[:]=t.m.mat_rgba
    m.cam_pos[:]=t.m.cam_pos
    m.cam_quat[:]=t.m.cam_quat
    if case in WALLS:
        x={"low":.217,"high":.218,"blocked":.213,"left":.279,"right":.142,
           "over":.227,"barrier":.380}[case]
        m.body("wall_"+case).pos[:]=[x+np.random.default_rng(seed).uniform(-.003,.003),
                                     -.009,WALLS[case][2]/2]
    if case=="changed":
        m.body(kind).pos[0]+=.032
    if case=="far":
        m.body(kind).pos[:2]=[.437,-.222]
    d=other.d=mj.MjData(m)
    assert (m.nq,m.nv,m.nu)==(t.m.nq,t.m.nv,t.m.nu)
    for k in ("qpos","qvel","ctrl","qacc_warmstart"):
        getattr(d,k)[:]=getattr(t.d,k)
    d.time=t.d.time
    mj.mj_forward(m,d)
    assert np.linalg.norm(other.tcp()-t.tcp())<.0001
    return other
