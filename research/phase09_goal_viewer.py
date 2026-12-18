"""Phase 9p. Interactive replay of measured Kaggle trajectories, with no live inference."""
import argparse
from pathlib import Path
from queue import SimpleQueue
import threading
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree as ET

import numpy as np

import phase09_objects as obj
from phase09_goal_archive import KEYS, DEFAULTS, load
from phase09_mujoco import REV, NAMES, indices

ASSETS = Path.home()/".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"/REV
SPEEDS = (.25,.5,1.,2.,4.)
NAMES_UI = ("Classical FSM","FSM + BC 100","FSM + ACT 100","FSM + Diffusion 100",
            "Goal BC","Goal BC + mean history","FSM + Residual")
SCOPE = ("Classical control","Jaw only","Jaw only","Jaw only  |  Pilot",
         "6 axes: descend + close","6 axes: descend + close  |  Diagnostic",
         "Jaw correction  |  Contact only")
DIGITS = "1234567"


class Player:
    def __init__(self,tracks,policy="act",seed=None,speed=1.):
        self.tracks = tracks
        self.speed = speed
        self.select(policy,seed)

    def select(self,policy,seed=None):
        if seed is None:
            seed = DEFAULTS[KEYS.index(policy)]
        if (policy,seed) not in self.tracks:
            raise ValueError(f"No recording for {policy} on {seed}. Choices: "
                             f"{[s for k,s in self.tracks if k==policy]}")
        self.policy, self.seed = policy,seed
        self.data = self.tracks[policy,seed]
        self.elapsed = 0.
        self.paused = False

    @property
    def duration(self):
        return self.data["time"][-1]

    @property
    def index(self):
        return int(np.searchsorted(self.data["time"],self.elapsed,side="right")-1)

    def tick(self,dt):
        if not self.paused:
            self.elapsed = min(self.duration,self.elapsed+dt*self.speed)
            self.paused = self.elapsed>=self.duration

    def key(self,k):
        if k in DIGITS:
            policy = KEYS[int(k)-1]
            seed = self.seed if (policy,self.seed) in self.tracks else None
            self.select(policy,seed)
        elif k=="S":
            seeds = sorted(s for p,s in self.tracks if p==self.policy)
            self.select(self.policy,seeds[(seeds.index(self.seed)+1)%len(seeds)])
        elif k in "[]":
            i = SPEEDS.index(self.speed)+(1 if k=="]" else -1)
            self.speed = SPEEDS[min(max(i,0),len(SPEEDS)-1)]
        elif k=="R" or (k==" " and self.elapsed>=self.duration):
            self.elapsed,self.paused = 0.,False
        elif k==" ":
            self.paused = not self.paused
        elif k=="X":
            self.elapsed,self.paused = self.duration,True
        elif k in "GP":
            # Give the viewer a short lead-in. Missing phases are never synthesized.
            match = np.flatnonzero(self.data["state"]==("GRASP" if k=="G" else "PLACE"))
            if match.size:
                self.elapsed,self.paused = max(0.,self.data["time"][match[0]]-.3),False

    def overlay(self):
        i,d = self.index,self.data
        number = KEYS.index(self.policy)
        meta = d["meta"]
        end = i==len(d["state"])-1
        fsm = d["state"][i]
        learned = ((fsm=="GRASP" and number!=0) or
                   (fsm=="DESCEND" and self.policy in ("goal","goal_history")))
        result = "PAUSED" if self.paused else "PLAY"
        if end:
            if self.policy=="residual":
                result = "Contact only / Lift and HOME untested"
            elif int(meta["complete"]):
                result = "SUCCESS / HOME"
            else:
                result = "SAFE STOP / "+meta["reason"]
        forces = d["sensor"][i-1] if i else (0.,0.,0.)
        both,up,inside,_ = d["audit"][i-1] if i else (False,)*4
        grasp = "HELD" if up else ("BOTH PADS" if both else "RELEASED" if inside else "--")
        placed = (i>=60 and d["audit"][i-60:i,2].all())
        home = end and int(meta["complete"])
        name = f"9p   {number+1} / {NAMES_UI[number]}    #{self.seed}"
        controller = "MODEL + FSM" if learned else "FSM"
        if end:
            controller = "SEGMENT END" if meta["reason"]=="segment_end" else "END"
        left = (f"{name}\nLearned: {SCOPE[number] if number else 'none'}\n"
                f"{fsm}   |   {controller}\n"
                f"{result}    {self.elapsed:.2f} / {self.duration:.2f} s   {self.speed:g}x")
        right = (f"Grasp   {grasp}\nPlacement   {'YES' if placed else 'settling' if inside else '--'}"
                 f"\nHOME   {'YES' if home else '--'}\n"
                 f"Pads   {forces[0]:.2f} / {forces[1]:.2f} N\nFloor   {forces[2]:.3f} N")
        if end and self.policy!="residual":
            right += "\nStrict   "+("PASS" if int(meta["strict"]) else "FAIL")
        return [(None,0,left,""),(None,1,right,""),
                (None,2,"1 FSM   2 BC   3 ACT   4 Diffusion   5 Goal BC   6 Mean history   7 Residual"
                        "\nS seed    [ ] speed    Space pause    R restart    G grasp    P place    X end"
                        "\nF free    T top    W wrist    |    KAGGLE REPLAY  /  NO LIVE INFERENCE","")]


class Display:
    def __init__(self,mj,assets):
        # Match the catalog's XML round trip, keeping just the two destination shapes.
        root = assets.resolve()
        with TemporaryDirectory() as td:
            xml = Path(td)/"display.xml"
            base = obj.build(mj,root,circular=False)
            mj.mj_saveLastXML(str(xml),base)
            doc = ET.parse(xml).getroot()
            doc.find("compiler").set("meshdir",str(root/"robotstudio_so101/assets"))
            world = doc.find("worldbody")
            world.find("body[@name='bin']").set("name","square_bin")
            obj.round_bin(ET.SubElement(world,"body",name="round_bin",pos=".18 .15 0"))
            m = self.m = mj.MjModel.from_xml_string(ET.tostring(doc,encoding="unicode"))
        self.qa,self.ua = indices(mj,m)[:2]
        self.va = [m.joint(n).dofadr[0] for n in NAMES]
        self.mj = mj
        self.d = mj.MjData(m)
        self.bins = [m.body(n) for n in ("round_bin","square_bin")]
        for b in self.bins:
            m.geom_rgba[m.geom_bodyid==b.id] = [.10,.49,.91,1.]
        m.geom("block_shape").rgba[:] = [.95,.21,.07,1.]
        m.light_castshadow[:] = False
        for j,name in enumerate(obj.ITEMS):
            self.d.joint(name+"_free").qpos[:3] = [-4,-j,-5]

    def frame(self,r,i):
        d = self.d
        for b in self.bins:
            if b.name==r["meta"]["shape"]:
                b.pos[:],b.quat[:] = r["bin"][:3],r["bin"][3:]
            else:
                b.pos[:] = [-3,-2,0]
        d.time = r["time"][i]
        d.qpos[self.qa] = r["q"][i]
        d.qvel[self.va] = r["velocity"][i]
        d.ctrl[self.ua] = r["command"][i-1] if i else r["q"][0]
        cube = d.joint("block_free").qpos
        cube[:] = r["cube"][i]
        cube[3:] /= np.linalg.norm(cube[3:])
        self.mj.mj_forward(self.m,d)

    def camera(self,cam,k):
        if k=="F":
            cam.type = self.mj.mjtCamera.mjCAMERA_FREE
        elif k in "TW":
            cam.fixedcamid = self.m.camera("top" if k=="T" else "wrist_cam").id
            cam.type = self.mj.mjtCamera.mjCAMERA_FIXED


def bindings(mj,view):
    # Numeric shortcuts toggle native geometry groups, including the arm meshes on 2.
    saved = [(view.opt.geomgroup,i,view.opt.geomgroup[i])
             for i in range(1,len(view.opt.geomgroup))]
    for flags,names in ((view.opt.flags,mj.mjVISSTRING),(view.user_scn.flags,mj.mjRNDSTRING)):
        saved.extend((flags,i,flags[i]) for i,(_,_,key) in enumerate(names)
                     if key and key in "STWFRGPX")
    return saved


def show(player,assets,check=False):
    import mujoco as mj
    import mujoco.viewer

    display = Display(mj,assets)
    display.frame(player.data,0)
    queue = SimpleQueue()
    def on_key(key):
        if 32<=key<=126:
            queue.put(chr(key).upper())
    script = iter("3 [] RGTWPF"+"".join(k+"XSRGXS" for k in DIGITS)+"3R") if check else None
    visited = set()
    previous_threads = set(threading.enumerate())
    with mj.viewer.launch_passive(display.m,display.d,key_callback=on_key,
                                  show_left_ui=False,show_right_ui=False) as view:
        rendering = [t for t in threading.enumerate() if t not in previous_threads and t.daemon]
        with view.lock():
            saved = bindings(mj,view)
            view.cam.lookat[:] = [.15,0,.115]
            view.cam.distance = .82
            view.cam.azimuth,view.cam.elevation = 145,-26
        prev = time.monotonic()
        while view.is_running():
            now = time.monotonic()
            if check:
                event = next(script,None)
                if event is None:
                    break
                queue.put(event)
            else:
                player.tick(now-prev)
            prev = now
            with view.lock():
                if check and event in "12345":
                    view.opt.geomgroup[int(event)] ^= 1
                for array,index,value in saved:
                    array[index] = value
                while not queue.empty():
                    k = queue.get()
                    player.key(k)
                    display.camera(view.cam,k)
                display.frame(player.data,player.index)
                if check:
                    r = player.data
                    assert view.opt.geomgroup[2]
                    assert np.isfinite(display.d.cam_xpos).all()
                    np.testing.assert_allclose(display.d.body(r["meta"]["shape"]).xpos,r["bin"][:3],atol=1e-6)
                    np.testing.assert_allclose(display.d.body("block").xpos,r["cube"][player.index,:3],atol=1e-6)
                    if player.index==len(r["time"])-1:
                        visited.add((player.policy,player.seed))
            view.set_texts(player.overlay())
            view.sync()
            time.sleep(.07 if check else .008)
    for thread in rendering:
        thread.join(timeout=5)
        if thread.is_alive():
            raise RuntimeError("Viewer thread did not close")
    if check:
        assert visited==set(player.tracks)
        print(mj.__version__,"verified",len(visited),"terminal poses")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy",choices=KEYS,default="act")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    parser.add_argument("--assets",type=Path,default=ASSETS)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    try:
        player = Player(load(),args.policy,args.seed,args.speed)
    except ValueError as error:
        parser.error(str(error))
    show(player,args.assets,args.check)
