"""Object registry and rigid visual proxies, in metres. No grasp labels."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

import phase09_hover as h


@dataclass(frozen=True)
class Part:
    name: str
    height_mm: float
    radius_mm: float
    role: str = "object"
    real_examples: str = ""
    grasp: str = "unverified"


# Order defines numeric labels. Novel mesh variants share a class, withheld unknowns do not.
PARTS = (
    Part("glasses", 24, 66, real_examples="0-34"),
    Part("block", 28, 20),  # historical MuJoCo name for the cube
    Part("can", 38, 13),
    Part("brick", 32, 25),
    Part("ball", 34, 17),
    Part("pipe", 42, 19),
    Part("bottle", 75, 18),
    Part("cup", 56, 29),
    Part("sponge", 19, 41),
    Part("pen", 11, 63, real_examples="16 22 30 34-44"),
    Part("pliers", 16, 65, real_examples="11 20 24 26 29 32"),
    Part("clip", 27, 37, real_examples="13 17 25 26 28 31 34"),
    Part("tin", 17, 35, real_examples="14 21 25 32"),
    Part("pink_bar", 13, 26, real_examples="12 19 28 30 33"),
    Part("dark_case", 22, 43, real_examples="15 24 27 29 33"),
    Part("soft_bundle", 48, 53, real_examples="10 18 31", grasp="deformation unmodelled"),
    Part("yellow_tube", 16, 34, real_examples="23 27 28"),
    Part("round_bin", 48, 105, "destination", grasp="not a target"),
    Part("square_bin", 48, 138, "destination", "0-42", "not a target"),
)
NAMES = tuple(p.name for p in PARTS)
OBJECTS = tuple(p.name for p in PARTS if p.role == "object")
DESTS = tuple(p.name for p in PARTS if p.role == "destination")
VARIANTS = {"mug": "cup", "capped_pen": "pen", "flask": "bottle"}
UNKNOWN = ("cross", "puck")
SIZES = {p.name: (p.height_mm, p.radius_mm) for p in PARTS}
SIZES.update(mug=(56, 51), capped_pen=(15, 67), flask=(75, 24), cross=(12, 39), puck=(10, 29))
EXTRA = (*OBJECTS[4:], *VARIANTS, *UNKNOWN)


def new_prop(world, name):
    body = ET.SubElement(world, "body", name=name, pos="-3 0 -5")
    ET.SubElement(body, "freejoint", name=name+"_free")

    def piece(shape, pos, size, yaw=0., pitch=0.):
        attrs = dict(type=shape, pos=h.obj.vec(np.array(pos)*.001), size=h.obj.vec(np.array(size)*.001),
                     rgba=".35 .53 .8 1", density="480", friction=".9 .004 .001")
        if pitch:
            attrs["quat"] = h.obj.vec([np.cos(pitch/2), 0, np.sin(pitch/2), 0])
        elif yaw:
            attrs["quat"] = h.obj.vec([np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
        ET.SubElement(body, "geom", **attrs)

    if name == "ball":
        piece("sphere", (0, 0, 0), (17,))
    elif name in ("pipe", "cup", "mug"):
        radius, height = (16, 21) if name == "pipe" else (25, 28)
        for theta in np.arange(24)*np.pi/12:
            piece("box", (radius*np.cos(theta), radius*np.sin(theta), 0),
                  (2, (radius+2)*np.tan(np.pi/24), height), theta)
        if name != "pipe":
            piece("cylinder", (0, 0, -26), (25, 2))
        if name == "mug":
            for sign in (-1, 1):
                piece("box", (35, 0, sign*14), (11, 3, 3))
            piece("box", (45, 0, 0), (3, 3, 15))
    elif name in ("bottle", "flask"):
        if name == "bottle":
            piece("cylinder", (0, 0, -13), (17, 24.5))
        else:
            piece("box", (0, 0, -13), (19, 12, 24.5))
        piece("cylinder", (0, 0, 21), (8, 9.5))
        piece("cylinder", (0, 0, 34), (10, 3.5))
    elif name in ("pen", "yellow_tube", "capped_pen"):
        half, radius = {"pen": (60, 5.5), "yellow_tube": (32, 8), "capped_pen": (60, 5.5)}[name]
        piece("cylinder", (0, 0, 0), (radius, half), pitch=np.pi/2)
        if name == "capped_pen":
            piece("box", (47, 0, 0), (17, 8, 7.5))
    elif name == "pliers":
        piece("cylinder", (17, 0, 0), (9, 8))
        for s in (-1, 1):
            piece("box", (-21, 13*s, 0), (38, 5, 7), -.29*s)
            piece("box", (37, 4*s, 0), (22, 4, 6), -.16*s)
    elif name == "clip":
        piece("cylinder", (0, 0, 0), (7, 13.5))
        for s in (-1, 1):
            piece("box", (0, s*5, 0), (33, 3, 10), .15*s)
    elif name == "soft_bundle":
        piece("ellipsoid", (0, 0, 0), (40, 27, 24))
        for s in (-1, 1):
            piece("ellipsoid", (29, 16*s, 2), (16, 11, 12))
    elif name == "cross":
        for a in (0, np.pi/2):
            piece("box", (0, 0, 0), (37, 6, 6), a)
    elif name == "puck":
        piece("cylinder", (0, 0, 0), (29, 5))
    else:
        dim = {"pink_bar": (23, 9, 6.5), "dark_case": (40, 12, 11),
               "tin": (28, 18, 8.5), "sponge": (34, 20, 9.5)}[name]
        piece("box", (0, 0, 0), dim)
        if name == "tin":
            piece("box", (0, 0, 7), (29, 18.5, 1.5))


def build(mj):
    root = next(h.INPUT.rglob("scene_check.json")).with_name("sim_assets")
    base = h.obj.build(mj, root, circular=False)
    path = Path("/kaggle/temp/base_scene.xml")
    mj.mj_saveLastXML(str(path), base)
    tree = ET.parse(path).getroot()
    tree.find("compiler").set("meshdir", str(root/"robotstudio_so101/assets"))
    world = tree.find("worldbody")
    original = world.find("body[@name='bin']")
    original.set("name", "square_bin")
    other = ET.SubElement(world, "body", name="round_bin", pos="-3 -2 0")
    h.obj.round_bin(other)
    for name in EXTRA:
        new_prop(world, name)
    # Second instances allow same-class selection. Only the first four need cloning here.
    for name in h.obj.ITEMS:
        clone = deepcopy(world.find("body[@name='"+name+"']"))
        for element in clone.iter():
            if "name" in element.attrib:
                element.set("name", "second_"+element.get("name"))
        world.append(clone)
    for light in world.findall("light"):
        light.set("castshadow", "true")
    asset = tree.find("asset")
    ET.SubElement(asset, "texture", name="weave", type="2d", builtin="checker", width="64", height="64",
                  rgb1=".65 .68 .72", rgb2="1 1 1")
    for name in (*OBJECTS, *DESTS, *VARIANTS, *UNKNOWN, "table"):
        ET.SubElement(asset, "material", name="cloth_"+name, texture="weave", texrepeat="4 4", specular=".04")
        ET.SubElement(asset, "material", name="gloss_"+name, specular=".8", shininess=".7")
    ET.SubElement(world, "geom", name="shade", type="box", size=".08 .08 .001", pos="-3 0 1",
                  rgba=".22 .23 .21 1", contype="0", conaffinity="0")
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    m.vis.quality.offsamples = 1
    m.vis.quality.shadowsize = 256
    return m


def class_id(name):
    key = name.removeprefix("second_")
    return -1 if key in UNKNOWN else NAMES.index(VARIANTS.get(key, key))
