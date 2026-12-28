"""SmolVLA only, Windows / MuJoCo. Run with no options for 4 x 30 trials.

Uses zbnerd/SO-101-learning @ 17c4a4b. Phase 10.7/10.8 main layout rule
from phase10_zone_freeze.cohorts and phase10_aff_cpu.row, excluding the
additional 20 diagnostic cases. A single policy gets top + wrist RGB,
the six current joint positions and a fixed task. No reference action,
other policy, ground-truth target pose, or scripted return controls the arm.

The physical completion metric follows the phase09_compare Audit still
used by phase10_zone_loop via phase09_pitch_roll / phase09_range.measure.
This direct-policy adaptation uses an external task-done signal, contact
and drop checks, a 30s simulated limit and a command rate cap. No claim
about phase-labelled Strict or explicit target-confirmation scores.
Scene building and scoring adapted from the project's phase09_catalog,
table, reobserve, support, contact, place_audit, compare and scale_roll.
Run separately from the original jobs. No hardware control or Hub downloads.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from xml.etree import ElementTree as ET
from unittest.mock import patch

# Only affect this Python process. No Hub network requests, no Kaggle paths.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
if sys.platform == "win32":
    os.environ["MUJOCO_GL"] = "glfw"

import numpy as np
import mujoco as mj

ROOT = next((p for p in (Path.cwd(), *Path(__file__).resolve().parents, Path.home()/'SO-101-learning')
             if (p/"research/phase09_fsm_core.py").is_file()
             and (p/"research/phase10_zone_freeze.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Set-Location $HOME\\SO-101-learning before running this script")
sys.path.insert(0, str(ROOT/"research"))
import phase09_objects as obj
import phase09_mujoco as sim
from phase09_fsm_core import Context, Stop, Supervisor
from phase09_range_layout import Scene
from phase09_pair_protocol import START, JOBS, layout, fingerprint

HOME = np.array([0., -1.03, 1.03, .60, .047, obj.OPEN])
CORNERS = np.array(list(product([-.014, .014], repeat=3)))
CACHE = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME",
             Path.home()/".cache/huggingface"))/"hub"))
ASSETS = CACHE/"models--lerobot--so101-tabletop-mujoco/snapshots"/sim.REV
MODEL = CACHE/"models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
TASK = "Pick up the orange cube and place it in the bin, then return home."
GROUPS = dict(narrow="기존 환경", cube="큐브 위치 랜덤", bin="목적지 위치 랜덤", both="양쪽 위치 랜덤")
# Closed loop at 30 Hz. Limit actuator target changes in rad/s.
RATE = np.array([2., 2., 2., 2., 2.5, 1.6])
STRIDE = 15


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
        attrs = dict(type=shape, pos=obj.vec(np.array(pos)*.001), size=obj.vec(np.array(size)*.001),
                     rgba=".35 .53 .8 1", density="480", friction=".9 .004 .001")
        if pitch:
            attrs["quat"] = obj.vec([np.cos(pitch/2), 0, np.sin(pitch/2), 0])
        elif yaw:
            attrs["quat"] = obj.vec([np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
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


def build(mj, root, temp):
    base = obj.build(mj, root, circular=False)
    path = Path(temp)/"scene.xml"
    mj.mj_saveLastXML(str(path), base)
    tree = ET.parse(path).getroot()
    tree.find("compiler").set("meshdir", str(root/"robotstudio_so101/assets"))
    world = tree.find("worldbody")
    original = world.find("body[@name='bin']")
    original.set("name", "square_bin")
    other = ET.SubElement(world, "body", name="round_bin", pos="-3 -2 0")
    obj.round_bin(other)
    for name in EXTRA:
        new_prop(world, name)
    # Second instances allow same-class selection. Only the first four need cloning here.
    for name in obj.ITEMS:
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


ALL = (*OBJECTS, *DESTS, *VARIANTS, *UNKNOWN, *("second_"+n for n in obj.ITEMS))
PALETTE = np.array([[.89, .19, .11], [.1, .49, .91]])


class World:
    def __init__(self, assets):
        self.mj = mj
        with TemporaryDirectory() as temp:
            self.m = m = build(mj, assets.resolve(), temp)
        self.opts = mj.MjvOption()
        self.opts.sitegroup[:] = 0
        self.opts.geomgroup[2:5] = (0, 1, 1)
        self.qa, self.ua, self.lo, self.hi = sim.indices(mj, m)
        self.va = m.jnt_dofadr[m.actuator_trnid[self.ua, 0]]
        self.pads = [m.geom(n).id for n in ("left_pad", "right_pad")]
        self.d = mj.MjData(m)
        self.geoms = {n: np.flatnonzero(m.geom_bodyid == m.body(n).id) for n in ALL}
        self.geoms["table"] = np.array([m.geom("table").id])
        self.size = m.geom_size.copy()
        self.local = m.geom_pos.copy()
        m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_MULTICCD)
        for name in ("pen", "yellow_tube"):
            i, = self.geoms[name]
            m.geom_priority[i] = 0
            m.geom_solref[i, 0] = .02
            m.geom_friction[i] = np.maximum([.9, .004, .0001], m.geom_friction[m.geom("table").id])
            m.geom_condim[i] = 6
            m.geom_friction[i, 2] = .001
        m.light_castshadow[:] = False
        self.surface("table", [.73, .68, .57], "gloss")
        if abs(m.opt.timestep - 1/600) > 1e-8:
            raise ValueError(f"Unexpected timestep {m.opt.timestep}")
        for name in ("top", "wrist_cam"):
            m.camera(name)

    def tcp(self):
        return self.d.geom_xpos[self.pads].mean(axis=0)

    def reset(self, row):
        self.clear(HOME)
        for name in ALL:
            if name not in DESTS:
                self.d.joint(name+"_free").qpos[0] = -60.
        mj.mj_forward(self.m, self.d)
        def pose(prefix):
            return tuple(float(row[prefix+"_"+key]) for key in ("x", "y", "yaw"))
        scene = Scene(row["shape"], pose("cube"), pose("dest"), int(row["draws"]))
        self.place(scene.props(prop))

    def clear(self, q):
        m, d = self.m, self.d
        self.mj.mj_resetData(m, d)
        for j, n in enumerate(ALL):
            if n in DESTS:
                m.body(n).pos[:] = [-4, -j, 0]
            else:
                d.joint(n+"_free").qpos[:3] = [-4, -j, -5]
        d.qpos[self.qa] = d.ctrl[self.ua] = q

    def surface(self, name, color, material):
        key = name.removeprefix("second_")
        mid = self.m.material(material+"_"+key).id
        self.m.geom_matid[self.geoms[name]] = mid
        self.m.mat_rgba[mid] = [*color, 1.]
        self.m.geom_rgba[self.geoms[name]] = [.5, .5, .5, 1.]

    def place(self, layout):
        for item in layout:
            name, xy, a = item["name"], item["xy"], item["angle"]
            factor = item["scale"]
            idx = self.geoms[name]
            self.m.geom_size[idx] = self.size[idx]*factor
            self.m.geom_pos[idx] = self.local[idx]*factor
            self.surface(name, PALETTE[item["color"]], item["material"])
            quat = [np.cos(a/2), 0, 0, np.sin(a/2)]
            if name in DESTS:
                self.m.body(name).pos[:] = [*xy, 0]
                self.m.body(name).quat[:] = quat
            else:
                z = SIZES[name.removeprefix("second_")][0]*factor/2000+.0005
                self.d.joint(name+"_free").qpos[:] = [*xy, z, *quat]
        self.mj.mj_forward(self.m, self.d)


def prop(name, xy, color=1, angle=0., scale=1., material="gloss"):
    return dict(name=str(name), xy=np.array(xy), color=int(color), angle=float(angle),
                scale=float(scale), material=str(material))


def sensed(t, closing):
    """Two scalar pad transducers plus robot contact alarm. IDs only go to the audit label."""
    mj,m,d=t.mj,t.m,t.d
    f=np.zeros(2)
    wrench=np.empty(6)
    bodies=[set(),set()]
    alarm=False
    for i,pair in enumerate(d.contact.geom):
        for side,g in enumerate(pair):
            if m.body_rootid[m.geom_bodyid[g]]!=m.body("base").id:
                continue
            if g not in t.pads or not closing:
                alarm=True
            if g in t.pads:
                k=t.pads.index(g)
                mj.mj_contactForce(m,d,i,wrench)
                f[k]+=max(wrench[0],0.)
                if wrench[0]>0:
                    bodies[k].add(int(m.geom_bodyid[pair[1-side]]))
    return f,alarm,bodies


class Sensors:
    """Simulated bin-base load cell and wall contact strip. Neither identifies the other body."""
    def __init__(self,t):
        m=t.m
        self.floor={m.geom(n).id for n in ("bin_floor","bin_0")}
        self.walls={i for i,b in enumerate(m.geom_bodyid) if m.body(b).name in
                    ("round_bin","square_bin") and i not in self.floor}

    def read(self,t):
        f,alarm,_=sensed(t,True)
        load=0.
        wrench=np.empty(6)
        for i,(a,b) in enumerate(t.d.contact.geom):
            if a in self.walls or b in self.walls:
                alarm=True
            if a in self.floor or b in self.floor:
                t.mj.mj_contactForce(t.m,t.d,i,wrench)
                load+=max(0,wrench[0])
        return f,alarm,load


def relative_extents(pos,rotation,center,axes):
    return (pos+CORNERS@rotation.T-center)@axes


def stamp(t,shape):
    # Audit the initial state, including the otherwise static bin.
    scene=np.r_[t.d.qpos,t.d.qvel,t.d.ctrl,t.d.body(shape).xpos,t.d.body(shape).xquat]
    return hashlib.sha256(scene.astype("<f8").tobytes()).hexdigest()


def outcome(rows,clean):
    """Post-hoc, independent of the names of the controller's phases."""
    def run(key,n,begin=0):
        streak=0
        for i,r in enumerate(rows[begin:],begin):
            streak=streak+1 if r[key] else 0
            if streak>=n:
                return i
        return -1
    lift=run("lift",3)
    held=run("lift",60)
    stable=run("seated",60,held+1) if held>=0 else -1
    settled=bool(clean and stable>=0 and all(r["seated"] for r in rows[stable:]))
    reached=settled and len(rows)>=15 and all(r["home"] for r in rows[-15:])
    return dict(bilateral=int(any(r["both"] for r in rows)),lift=int(lift>=0),hold=int(held>=0),
                placed=int(settled),complete=int(reached),stable_frame=stable,
        max_rise_mm=max(0.,max((r["rise_mm"] for r in rows),default=0.)),
                closest_mm=min((r["distance_mm"] for r in rows),default=None))


class Audit:
    def __init__(self,t,shape):
        self.t=t
        self.shape=shape
        self.rows=[]
        self.start=t.d.body("block").xpos[2]
        self.digest=stamp(t,shape)
        self.idx=t.m.jnt_dofadr[t.m.joint("block_free").id]
        self.floor={t.m.geom(n).id for n in ("bin_floor","bin_0")}

    def sample(self):
        t=self.t
        m,d=t.m,t.d
        obj,b=d.body("block"),d.body(self.shape)
        pads=set()
        supported=False
        for pair in d.contact.geom:
            for a,g in (pair,pair[::-1]):
                if m.geom_bodyid[a]==m.body("block").id:
                    if g in t.pads:
                        pads.add(g)
                    if g in self.floor:
                        supported=True
        rise=obj.xpos[2]-self.start
        pts=relative_extents(obj.xpos,obj.xmat.reshape(3,3),b.xpos,b.xmat.reshape(3,3))
        xy=pts[:,:2]
        fits=(np.linalg.norm(xy,axis=1).max()<=.100 if self.shape=="round_bin"
              else (abs(xy)<=[.100,.087]).all())
        v=d.qvel[self.idx:self.idx+6]
        q=d.qpos[t.qa]
        self.rows.append(dict(both=len(pads)==2,lift=len(pads)==2 and rise>=.045 and not supported,
            seated=bool(fits and pts[:,2].min()>=.003 and pts[:,2].max()<=.048 and supported and
                        not pads and q[5]>=.47 and np.linalg.norm(v[:3])<.005 and np.linalg.norm(v[3:])<.1),
            home=bool(max(abs(q-HOME))<=.01 and max(abs(d.qvel[t.va]))<=.02),
            rise_mm=1000*rise,distance_mm=1000*np.linalg.norm(t.tcp()-obj.xpos)))

    def result(self,clean):
        return dict(initial=self.digest,frames=len(self.rows),**outcome(self.rows,clean))


# Frozen joint statistics (radians), computed before this run from the
# 29 separate 9p-A successful calibration demonstrations. No runtime replay.
# This is an SO-101 transfer assumption, not an official base-checkpoint scaler.
def calibration():
    return tuple(np.array(v,dtype=np.float64) for v in (
        [0.24336649154114012,-0.027660663065509718,0.10370776935739089,
         1.286907660063877,0.2855508753378842,0.38876358271054745],
        [0.9920174358361066,0.36860171198466746,0.31946797955089334,
         0.21602523160903117,0.9679775496167898,0.08991916348382527],
        [0.24365961395625,-0.028537224305678056,0.1034818179027368,
         1.286707843462684,0.2857931845281237,0.3844218673536141],
        [0.9918258681811671,0.3689739195506995,0.3197850147920382,
         0.21640951161005,0.9677878595504025,0.09491281319677806],
    ))


class Agent:
    def __init__(self, folder):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.utils.constants import OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the current Python environment")
        self.torch = torch
        self.state_key = OBS_STATE
        self.smean,self.sstd,self.amean,self.astd = calibration()
        self.net = SmolVLAPolicy.from_pretrained(str(folder), local_files_only=True).to("cuda").eval()
        cfg = self.net.config
        keys = [f"observation.images.camera{i}" for i in (1,2)]
        if not set(keys).issubset(cfg.image_features) or cfg.chunk_size < STRIDE or cfg.adapt_to_pi_aloha:
            raise ValueError("This adapter requires SmolVLA base with the expected camera and joint layout")
        self.views = dict(zip(keys, ("top","wrist_cam"), strict=True))
        tok = self.net.model.vlm_with_expert.processor.tokenizer
        encoded = tok([TASK+"\n"], return_tensors="pt", padding="max_length",
                      truncation=True, max_length=cfg.tokenizer_max_length)
        self.text = {OBS_LANGUAGE_TOKENS: encoded["input_ids"].cuda(),
                     OBS_LANGUAGE_ATTENTION_MASK: encoded["attention_mask"].bool().cuda()}

    def reset(self, seed):
        self.net.reset()
        self.torch.manual_seed(seed)

    def predict(self, q, frames):
        torch = self.torch
        x = (q-self.smean)/(self.sstd+1.e-8)
        batch = {**self.text, self.state_key: torch.as_tensor(x[None], dtype=torch.float32, device="cuda")}
        for key, camera in self.views.items():
            batch[key] = torch.from_numpy(frames[camera]).permute(2,0,1)[None].contiguous().cuda().float()/255.
        with torch.inference_mode():
            z = self.net.predict_action_chunk(batch)[0,:STRIDE].detach().float().cpu().numpy()
        if z.shape != (STRIDE,6) or not np.isfinite(z).all():
            raise ValueError("Invalid SmolVLA action chunk. No benchmark score.")
        return z*self.astd + self.amean


def make_scenes():
    # The main 120 from research/phase10_zone_freeze.py. Interleave rather
    # than shard among three Kaggle workers. No success-dependent resampling.
    if tuple(JOBS) != tuple(GROUPS):
        raise ValueError("Unexpected condition order in the repository")
    rows = []
    for j in range(30):
        for i, group in enumerate(JOBS):
            seed = 4871000 + i*1000 + j
            with patch.dict(START, {group:seed}):
                scene = layout(group, seed)
            rows.append(dict(group=group,seed=seed,scene=fingerprint(scene),
                shape=scene.shape,draws=scene.attempts,
                cube_x=float(scene.cube[0]),cube_y=float(scene.cube[1]),cube_yaw=float(scene.cube[2]),
                dest_x=float(scene.dest[0]),dest_y=float(scene.dest[1]),dest_yaw=float(scene.dest[2])))
    if len({r["scene"] for r in rows})!=120 or len({r["seed"] for r in rows})!=120:
        raise RuntimeError("Duplicate scenes or seeds")
    for group in GROUPS:
        for shape in ("round_bin","square_bin"):
            if sum(r["shape"]==shape and r["group"]==group for r in rows)!=15:
                raise RuntimeError("Unexpected shape balance")
    return rows


def check_pose(t, row):
    def check(name, x, y, angle):
        body = t.d.body(name)
        np.testing.assert_allclose(body.xpos[:2],[x,y],atol=1.e-7,rtol=0)
        quat = np.array([np.cos(angle/2),0,0,np.sin(angle/2)])
        np.testing.assert_allclose(abs(quat @ body.xquat),1.,atol=1.e-7,rtol=0)
    check("block",row["cube_x"],row["cube_y"],row["cube_yaw"])
    check(row["shape"],row["dest_x"],row["dest_y"],row["dest_yaw"])
    np.testing.assert_allclose(t.d.qpos[t.qa],HOME,atol=1.e-8,rtol=0)
    np.testing.assert_allclose(t.d.ctrl[t.ua],HOME,atol=1.e-8,rtol=0)


def collision_pairs(t, sensors):
    m = t.m
    def label(g):
        return (m.body(m.geom_bodyid[g]).name or "world")+"/"+(m.geom(g).name or str(g))
    def alarm(g):
        return g in sensors.walls or (m.body_rootid[m.geom_bodyid[g]]==m.body("base").id
                                      and g not in t.pads)
    return "|".join(sorted({label(a)+" vs "+label(b) for a,b in t.d.contact.geom
                            if alarm(a) or alarm(b)}))


def episode(t, renderer, agent, row):
    seed = int(row["seed"])
    t.reset(row)
    check_pose(t,row)
    agent.reset(seed)
    contacts = ''
    stop_step = 0
    calls = 0
    infer_time = 0.0
    m, d = t.m, t.d
    audit = Audit(t, row["shape"])
    sensors = Sensors(t)
    guard = Supervisor(t.lo, t.hi)
    c = Context(f"smolvla/{seed}", state="APPROACH", target="one", destination="one")
    stop = "horizon"
    limited = clipped = 0
    held = high = 0
    dropped = unexpected = False
    start = perf_counter()
    cube_id = m.body("block").id
    table_id = m.geom("table").id
    try:
        for k in range(900):
            begin = perf_counter()
            q = d.qpos[t.qa].copy()
            prev = d.ctrl[t.ua].copy()
            if k % STRIDE == 0:
                frames = {}
                for camera in agent.views.values():
                    renderer.update_scene(d, camera=camera, scene_option=t.opts)
                    frames[camera] = renderer.render().copy()
                inference = perf_counter()
                chunk = agent.predict(q, frames)
                infer_time += perf_counter()-inference
                calls += 1
            raw = chunk[k % STRIDE]
            target = raw
            goal = np.clip(target, t.lo, t.hi)
            u = prev + np.clip(goal-prev, -RATE/30., RATE/30.)
            u = np.clip(u, t.lo, t.hi)
            clipped += int(np.any(abs(target-goal)>1.e-8))
            limited += int(np.any(abs(goal-u)>1.e-8))
            c.invalidate()
            c.robot = q, d.qvel[t.va].copy(), prev
            c.stamp, c.observation = d.time, {"frame":k}
            guard.check(c, begin, perf_counter())
            guard.approve(c,[u],True,d.time,c.robot)
            for j in range(20):
                cmd = prev + (u-prev)*((j+1)/20)
                guard.check(c,begin,perf_counter())
                guard.before(c,d.qpos[t.qa],d.qvel[t.va],cmd,d.time)
                d.ctrl[t.ua] = cmd
                mj.mj_step(m,d)
                stop_step += 1
                guard.after(d.qpos[t.qa],d.qvel[t.va],d.time,m.opt.timestep)
                force, alarm, load = sensors.read(t)
                if d.warning.number.any() or not np.isfinite([*force,load]).all():
                    raise RuntimeError("MuJoCo reported invalid sensor/physics data")
                if alarm:
                    contacts = collision_pairs(t,sensors)
                    raise Stop("collision")
                if max(force)>12. or load>3.:
                    raise Stop("overload")
                # Scoring only. Object state cannot affect the predicted target.
                touch = support = False
                for a, b in d.contact.geom:
                    if m.geom_bodyid[b] == cube_id:
                        a,b = b,a
                    if m.geom_bodyid[a] != cube_id:
                        continue
                    touch |= b in t.pads
                    support |= b in sensors.floor
                    if b not in t.pads and b not in sensors.floor and b != table_id:
                        unexpected = True
                z = d.body("block").xpos[2]
                if held >= 60 and not support and not touch and high-z > .005:
                    dropped = True
                if touch or support:
                    high = z
            audit.sample()
            mj.mj_forward(m,d)
            frame = audit.rows[-1]
            held = held+1 if frame["lift"] else (held if held>=60 else 0)
            if held>=60 and frame["home"] and frame["seated"] and audit.result(True)["complete"]:
                stop = "task_done"
                break
    except Stop as e:
        stop = str(e)
    clean = stop in ("task_done","horizon") and not (dropped or unexpected)
    result = audit.result(clean)
    return dict(group=row["group"], seed=seed, shape=row["shape"], scene=row["scene"],
                contacts=contacts,physics_steps=stop_step,sim_seconds=round(d.time,5),
                chunks=calls,chunk_ms=round(1000*infer_time/max(1,calls),2),
                stop=stop, dropped=int(dropped), unexpected=int(unexpected),
                clipped=clipped, rate_limited=limited, wall_seconds=round(perf_counter()-start,2),
                **result)


def summarize(done):
    out = []
    for key,label in GROUPS.items():
        trials = [r for r in done if r["group"]==key]
        n = len(trials)
        hits = sum(int(r["complete"]) for r in trials)
        if n>30 or len({r["seed"] for r in trials}) != n:
            raise ValueError("Unexpected trial count or duplicate seed")
        pct = round(100*hits/n, 1) if n else None
        out.append(dict(condition=label,group=key,success=hits,attempts=n,
                        success_pct=pct,finished=(n==30)))
    return out


def show(done):
    status = "최종" if len(done)==120 else "중간"
    print(f"\nSmolVLA   {status} 결과   {len(done)}/120")
    for r in summarize(done):
        rate = "미측정" if not r["attempts"] else f"{r['success_pct']:.1f}%"
        print(f"{r['condition']}    {r['success']}/{r['attempts']}    {rate}")
    print(flush=True)


def save_csv(path, records):
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=ASSETS)
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--all",action="store_true",help="All 120 trials (default)")
    parser.add_argument("--resume",type=Path,help="Directory of an interrupted run of this script")
    args = parser.parse_args()
    if mj.__version__!="3.3.7":
        parser.error("Use mujoco==3.3.7")
    weightfile = args.model/"model.safetensors"
    if not weightfile.is_file():
        parser.error(f"Missing local weights at {args.model}")
    manifest = json.loads((ROOT/"results/phase09-scene-check-v1/scene_check.json").read_text(encoding="utf-8-sig"))
    for rel,digest in manifest["files"].items():
        if rel.startswith("robotstudio_so101/") and rel.endswith((".xml",".stl")):
            asset = args.assets/rel
            if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest()!=digest:
                parser.error(f"Missing or invalid asset {asset}")
    rows = make_scenes()
    print("SmolVLA | 4 conditions x 30 | MuJoCo | 17c4a4b",flush=True)
    run = args.resume or (ROOT/"outputs/smolvla"/datetime.now().strftime("vla4_%Y%m%d_%H%M%S_%f"))
    meta = dict(policy="SmolVLA",source="17c4a4b",split="phase10_zone_freeze main only",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                mujoco=mj.__version__,numpy=np.__version__,scene_rev=sim.REV,model=str(args.model.resolve()),
                weights_size=weightfile.stat().st_size,weights_modified=weightfile.stat().st_mtime_ns,
                views=["top","wrist_cam"],task=TASK,rate=RATE.tolist(),stride=STRIDE,
                calibration="fixed SO-101 simulation statistics from 29 separate 9p A demonstrations",
                scene_keys=[r["scene"] for r in rows],seeds=[r["seed"] for r in rows])
    settings = run/"settings.json"
    done = []
    if args.resume:
        if json.loads(settings.read_text(encoding="utf-8"))!=meta:
            parser.error("Run settings changed. Start a fresh run to avoid mixing results.")
        if (run/"trials.csv").exists():
            with (run/"trials.csv").open(encoding="utf-8-sig",newline="") as f:
                done = list(csv.DictReader(f))
            if len(done)>len(rows):
                parser.error("Unexpected trial count")
            for ref,r in zip(rows,done):
                if (r["group"]!=ref["group"] or int(r["seed"])!=ref["seed"]
                        or r["scene"]!=ref["scene"] or r["complete"] not in ("0","1")):
                    parser.error("Trial history does not match the requested split")
            show(done)
            if done:
                save_csv(run/"summary.csv",summarize(done))
    else:
        run.mkdir(parents=True,exist_ok=False)
        settings.write_text(json.dumps(meta,indent=2),encoding="utf-8")
        save_csv(run/"scenes.csv",rows)
    print("Output:",run,flush=True)
    if len(done)==len(rows):
        return
    world = World(args.assets)
    agent = Agent(args.model)
    with mj.Renderer(world.m,height=192,width=256) as renderer:
        for row in rows[len(done):]:
            result = episode(world,renderer,agent,row)
            done.append(result)
            save_csv(run/"trials.csv",done)
            save_csv(run/"summary.csv",summarize(done))
            print(f"{len(done):3d}/120  {GROUPS[row['group']]}  seed={row['seed']}  "
                  f"성공={result['complete']}  {result['stop']}  {result['wall_seconds']}s",flush=True)
            if len(done)%4==0:
                show(done)
    print("Saved:",run/"summary.csv",flush=True)


if __name__=="__main__":
    main()
