"""Reproducible tabletop geometry for SO-101. Dimensions in metres."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math

import numpy as np

ITEMS = ("glasses", "block", "can", "brick")
TITLES = ("안경", "주황 큐브", "파란 원통", "노란 블록")
COLORS = ("0.075 0.105 0.16 1", ".96 .30 .11 1", ".06 .48 .87 1", ".98 .71 .13 1")
# AABB half sizes in the object frame. Grasp across the local x direction.
HALF = np.array([[.018,.061,.012],[.014,.014,.014],[.012,.012,.019],[.011,.022,.016]])
WIDTH = (.018,.028,.024,.022)
BINSIZE = (.10,.087)
HEIGHT = .048
TCP_Z = -.093
OPEN = .48
SUBSTEPS = 20
BIN_RADIUS = .100


def vec(v):
    return " ".join(str(float(x)) for x in v)


def geometry(body, name, shape, pos, size, color, **kw):
    return ET.SubElement(body,"geom",name=name,type=shape,pos=vec(pos),size=vec(size),rgba=color,**kw)


def round_bin(body):
    # Each wall has its inner face tangent to the open disk. Overlap the ends.
    geometry(body,"bin_floor","cylinder",(0,0,.002),(BIN_RADIUS+.004,.002),".38 .84 .72 1")
    for i in range(32):
        a = i*math.tau/32
        r = BIN_RADIUS+.002
        geometry(body,f"bin_side_{i}","box",(r*math.cos(a),r*math.sin(a),HEIGHT/2),
                 (.002,(r+.002)*math.tan(math.pi/32),HEIGHT/2),".16 .64 .55 .85",
                 quat=vec([math.cos(a/2),0,0,math.sin(a/2)]))


def build(mj, root, circular=False):
    folder = Path(root)/"robotstudio_so101"
    tree = ET.parse(folder/"so101.xml").getroot()
    tree.find("compiler").set("meshdir",str(folder/"assets"))
    tree.find("option").attrib.update(timestep=str(1/(30*SUBSTEPS)),iterations="35",impratio="8")
    world = tree.find("worldbody")
    for mat in tree.findall("asset/material"):
        if not mat.get("name","").startswith("sts3215"):
            mat.set("rgba",".14 .61 .65 1")
    ET.SubElement(tree.find("visual"),"global",offwidth="1280",offheight="960")
    ET.SubElement(tree.find("visual"),"quality",offsamples="2",shadowsize="1024")
    ET.SubElement(tree,"statistic",center=".15 0 .11",extent=".90")
    ET.SubElement(world,"light",pos=".35 -.35 1.15",dir="-.15 .3 -1",diffuse=".72 .72 .72",castshadow="true")
    ET.SubElement(world,"camera",name="top",pos=".13 0 .87",xyaxes="0 -1 0 1 0 0",fovy="48")
    ET.SubElement(world,"camera",name="front",pos=".79 0 .43",xyaxes="0 1 0 -.48 0 .877",fovy="52")
    geometry(world,"table","box",(.12,0,-.023),(.43,.405,.023),".73 .68 .57 1")
    geometry(world,"foot","box",(0,0,-.001),(.087,.073,.002),".15 .2 .24 1",contype="0",conaffinity="0")
    # Silicone contact pads mounted on the inner faces of the stock jaws.
    pad = dict(mass="0",condim="4",priority="3",friction="1.55 .003 .0001",solref=".005 1",
               solimp=".93 .98 .002")
    geometry(world.find(".//body[@name='gripper']"),"left_pad","box",(-.007,0,-.093),
             (.002,.009,.008),".17 .21 .27 1",**pad)
    geometry(world.find(".//body[@name='moving_jaw_so101_v1']"),"right_pad","box",(-.014,-.0696,.0188),
             (.002,.008,.009),".17 .21 .27 1",**pad)
    # Regulate gripper force for compliant pinching. No direct binding of an object.
    tree.find("actuator/position[@name='gripper']").attrib.update(
        kp="20",kv="1.1",forcerange="-.60 .60",ctrlrange="-.10 1.7")
    bin_body = ET.SubElement(world,"body",name="bin",pos=".18 .15 0")
    x,y = BINSIZE
    for i,(pos,size) in enumerate([((0,0,.002),(x+.004,y+.004,.002)),
        ((x+.002,0,HEIGHT/2),(.002,y+.004,HEIGHT/2)),((-x-.002,0,HEIGHT/2),(.002,y+.004,HEIGHT/2)),
        ((0,y+.002,HEIGHT/2),(x,.002,HEIGHT/2)),((0,-y-.002,HEIGHT/2),(x,.002,HEIGHT/2))]):
        geometry(bin_body,"bin_"+str(i),"box",pos,size,".16 .64 .55 .78" if i else ".38 .84 .72 1")
        if i:
            geometry(bin_body,"rim_"+str(i),"box",(*pos[:2],HEIGHT),(*size[:2],.0018),
                     ".09 .45 .39 1",contype="0",conaffinity="0")
    for k,name in enumerate(ITEMS):
        body = ET.SubElement(world,"body",name=name,pos=vec((.2,.1*k,HALF[k,2]+.0005)))
        ET.SubElement(body,"freejoint",name=name+"_free")
        if k==0:
            # Folded glasses. The bridge, frames, lenses and temples share one rigid free body.
            geometry(body,"bridge","box",(0,0,.002),(.009,.014,.010),COLORS[0],mass=".004")
            for sign in (-1,1):
                label = "a" if sign<0 else "b"
                center = sign*.035
                for idx,s in enumerate((-1,1)):
                    geometry(body,label+"bar"+str(idx),"box",(.015*s,center,.004),
                             (.002,.025,.004),COLORS[0],mass=".001")
                    geometry(body,label+"rim"+str(idx),"box",(0,center+s*.024,.004),
                             (.015,.002,.004),COLORS[0],mass=".001")
                geometry(body,label+"lens","box",(0,center,.004),(.013,.022,.001),
                         ".28 .5 .70 .48",mass=".003",contype="0",conaffinity="0")
                geometry(body,label+"temple","box",(0,center,-.007),
                         (.004,.025,.005),COLORS[0],mass=".002")
        else:
            cylinder = name=="can"
            geometry(body,name+"_shape","cylinder" if cylinder else "box",(0,0,0),
                     HALF[k,[0,2]] if cylinder else HALF[k],COLORS[k],mass=".026",
                     friction=".95 .003 .0001",solref=".006 1")
    if circular:
        bin_body[:] = []
        round_bin(bin_body)
    m = mj.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
    assert m.nu==6 and m.nq==34 and m.neq==0
    return m
