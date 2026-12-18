"""9o and 9p. Select recorded Kaggle scenes and matched controllers in MuJoCo."""
import argparse
from pathlib import Path

import numpy as np

from phase09_goal_viewer import ASSETS, Display, Player, SPEEDS
from phase09_range_archive import load
from phase09_range_layout import LEGACY, POLICIES, START

GROUPS = (*START,*LEGACY)
TITLES = ("9o A / nominal","9o B / cube","9o C / bin","9o D / both",
          "9p A / nominal","9p B / both","9o 3a / legacy","9o 3b / preview only")
METHODS = ("FSM","FSM + ACT 100 jaw","Goal BC / down + close","Goal BC / mean history")
MARKS = dict(G="GRASP",L="LIFT",V="TRANSPORT",P="PLACE",J="VERIFY_PLACEMENT",H="RETURN_HOME")


class RangeDisplay(Display):
    def frame(self,r,i):
        # The old four-body diagnostic never commands motion. Hide its three
        # additional bodies again on every transition back to a single cube.
        for j,name in enumerate(("glasses","can","brick")):
            q = self.d.joint(name+"_free").qpos
            if r["meta"]["group"]=="3b":
                q[:] = r["others"][j]
                q[3:] /= np.linalg.norm(q[3:])
            else:
                q[:] = [-4,-j,-5,1,0,0,0]
        super().frame(r,i)


class Browser(Player):
    def __init__(self,tracks,group="pA",seed=None,policy="fsm",speed=1.):
        self.tracks = tracks
        self.speed = speed
        self.select(group,seed,policy)

    def seeds(self,group):
        return sorted(s for g,s,k in self.tracks if group==g and k=="fsm")

    def select(self,group,seed,policy):
        if seed is None:
            seed = self.seeds(group)[0]
        self.track_key = group,seed,policy
        if self.track_key not in self.tracks:
            raise ValueError(f"No record for {group} {seed} {policy}. "
                             f"Seeds {self.seeds(group)}. Only pA and pB include learned policies.")
        self.group,self.seed,self.policy = self.track_key
        self.data = self.tracks[self.track_key]
        self.elapsed,self.paused = 0.,False
        self.note = ""

    @property
    def demo(self):
        # Enter oA before cycling the eight groups. Every view uses the keyboard path.
        self.select("oA",None,"fsm")
        script = "FTWR [] GLVPJHX"
        for g in GROUPS:
            for _ in self.seeds(g):
                script += ("1X2X3X4X" if g.startswith("p") else "X")+"S"
            script += "B"
        return script+"NYAXMFMX"

    def key(self,k):
        self.note = ""
        group,seed,policy = self.track_key
        if k in "1234":
            method = POLICIES[int(k)-1]
            if (group,seed,method) in self.tracks:
                self.select(group,seed,method)
            else:
                self.note = "FSM only here. Press B for pA or pB."
        elif k=="B":
            g = GROUPS[(GROUPS.index(group)+1)%len(GROUPS)]
            self.select(g,None,policy if g.startswith("p") else "fsm")
        elif k=="M":
            g = "3a" if group!="3a" else "3b"
            self.select(g,seed if group in LEGACY else None,"fsm")
        elif k in "SANY":
            seeds = self.seeds(group)
            for i in range(1,len(seeds)+1):
                s = seeds[(seeds.index(seed)+(-i if k=="A" else i))%len(seeds)]
                r = self.tracks[group,s,policy]["meta"]
                if k in "SA" or (group!="3b" and int(r["complete"])==int(k=="Y")):
                    self.select(group,s,policy)
                    break
            else:
                self.note = "No matching run in this group"
        elif k in MARKS:
            match = np.flatnonzero(self.data["state"]==MARKS[k])
            if match.size:
                self.elapsed,self.paused = max(0.,self.data["time"][match[0]]-.3),False
            else:
                self.note = MARKS[k]+" not reached"
        elif k in " []RX":
            super().key(k)

    def overlay(self):
        d,i = self.data,self.index
        meta = d["meta"]
        end = i==len(d["state"])-1
        result = "PAUSED" if self.paused else "REPLAY"
        if end:
            result = ("NO DISPATCH" if self.group=="3b" else
                      "SUCCESS / HOME" if int(meta["complete"]) else "SAFE STOP")
            result += "  "+(meta["failure"]+" / "+meta["reason"] if meta["stop"]!="COMPLETE" else
                            "Strict "+("PASS" if int(meta["strict_complete"]) else "FAIL"))
        left = (f"{TITLES[GROUPS.index(self.group)]}    #{self.seed}    {meta['shape']}\n"
                f"{POLICIES.index(self.policy)+1}   {METHODS[POLICIES.index(self.policy)]}\n"
                f"{d['state'][i]}    {self.elapsed:.2f} / {self.duration:.2f} s    {self.speed:g}x\n"
                f"{result}\n{self.note}")
        pads = d["sensor"][i-1] if i else (0.,0.,0.)
        both,up,seated,_ = d["audit"][i-1] if i else (False,)*4
        grip = "Lifted" if up else "Both pads" if both else "Seated" if seated else "--"
        def mm(x):
            return " ".join(f"{v*1000:.1f}" for v in x[:3])
        right = (f"Cube XYZ mm   {mm(d['cube'][i])}\nBin origin mm   {mm(d['bin'])}\n"
                 f"L / R   {pads[0]:.2f} / {pads[1]:.2f} N     Floor   {pads[2]:.2f} N\n"
                 f"Jaw   {d['q'][i,5]:.3f} rad    {grip}")
        if end and self.group!="3b":
            # Matching the final pose is distinct from a completed HOME transition.
            right += (f"\nPhysical placement   {int(meta['physical'] or 0)}"
                      f"    HOME pose   {meta['home_pose']}    Complete   {meta['complete']}")
        bottom = ("1 FSM   2 ACT jaw   3 Goal BC   4 Mean history    |    B group    M 3a / 3b"
                  "\nA / S seed    Y success    N failure    G grasp    L lift    V carry    P place    J settle    H HOME"
                  "\nT top   W wrist   F free    [ ] speed    Space pause    R restart    X end    |    KAGGLE REPLAY")
        return [(None,0,left,""),(None,1,right,""),(None,2,bottom,"")]


def show(player,assets,check=False,display_type=RangeDisplay,title="9o + 9p"):
    """Render and handle GLFW input on the same thread, including text overlays."""
    import glfw
    import mujoco as mj

    display = display_type(mj,assets)
    if not glfw.init():
        raise RuntimeError("An Ubuntu desktop with OpenGL is required.")
    try:
        glfw.window_hint_string(glfw.X11_CLASS_NAME,"MuJoCo")
        glfw.window_hint_string(glfw.X11_INSTANCE_NAME,"MuJoCo")
        window = glfw.create_window(1280,720,f"MuJoCo | SO-101 | {title} | Kaggle replay",None,None)
        if not window:
            raise RuntimeError("Could not create the MuJoCo playback window.")
        glfw.make_context_current(window)
        glfw.swap_interval(0 if check else 1)
        ctx = mj.MjrContext(display.m,mj.mjtFontScale.mjFONTSCALE_150)
        try:
            render(glfw,mj,window,ctx,display,player,check)
        finally:
            ctx.free()
    finally:
        glfw.terminate()


def render(glfw,mj,window,ctx,display,player,check):
    m,d = display.m,display.d
    cam,opt = mj.MjvCamera(),mj.MjvOption()
    scene = mj.MjvScene(m,maxgeom=2000)
    cam.lookat[:] = [.15,0,.115]
    cam.distance,cam.azimuth,cam.elevation = .82,145,-26
    display.camera(cam,getattr(player,"start_camera","F"))
    actions = []
    last = glfw.get_cursor_pos(window)

    def key(w,k,scan,action,mods):
        if action==glfw.PRESS:
            if k==glfw.KEY_ESCAPE:
                glfw.set_window_should_close(w,True)
            elif 32<=k<=126:
                actions.append(chr(k).upper())

    def drag(w,x,y):
        nonlocal last
        dx,dy = x-last[0],y-last[1]
        last = x,y
        if cam.type!=mj.mjtCamera.mjCAMERA_FREE:
            return
        height = max(1,glfw.get_window_size(w)[1])
        if glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_LEFT):
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_RIGHT):
            action = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        mj.mjv_moveCamera(m,action,dx/height,dy/height,scene,cam)

    def scroll(w,x,y):
        if cam.type==mj.mjtCamera.mjCAMERA_FREE:
            mj.mjv_moveCamera(m,mj.mjtMouse.mjMOUSE_ZOOM,0,-.05*y,scene,cam)

    glfw.set_key_callback(window,key)
    glfw.set_cursor_pos_callback(window,drag)
    glfw.set_scroll_callback(window,scroll)
    script = iter(player.demo) if check else None
    visited = set()
    last_frame = glfw.get_time()
    while not glfw.window_should_close(window):
        glfw.poll_events()
        now = glfw.get_time()
        if check:
            k = next(script,None)
            if k is None:
                break
            key(window,ord(k),0,glfw.PRESS,0)
        elif not actions:
            player.tick(now-last_frame)
        last_frame = now
        for k in actions:
            player.key(k)
            display.camera(cam,k)
        actions.clear()

        r,i = player.data,player.index
        display.frame(r,i)
        if check:
            assert opt.geomgroup[2] and np.isfinite(d.cam_xpos).all()
            np.testing.assert_allclose(d.body(r["meta"]["shape"]).xpos,r["bin"][:3],atol=1e-6)
            np.testing.assert_allclose(d.body("block").xpos,r["cube"][i,:3],atol=1e-6)
            if player.group=="3b":
                for name,q in zip(("glasses","can","brick"),r["others"],strict=True):
                    np.testing.assert_allclose(d.body(name).xpos,q[:3],atol=1e-6)
            if i==len(r["time"])-1:
                visited.add(player.track_key)
        w,h = glfw.get_framebuffer_size(window)
        if not w or not h:
            glfw.wait_events_timeout(.05)
            continue
        rect = mj.MjrRect(0,0,w,h)
        mj.mjv_updateScene(m,d,opt,None,cam,mj.mjtCatBit.mjCAT_ALL,scene)
        if hasattr(display,"annotate"):
            display.annotate(scene,player)
        mj.mjr_render(rect,scene,ctx)
        if hasattr(display,"inset"):
            display.inset(rect,ctx,player)
        for _,corner,left,right in player.overlay():
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,corner,rect,left,right,ctx)
        glfw.swap_buffers(window)
        if not check:
            glfw.wait_events_timeout(.04 if player.paused else .005)
    if check:
        assert visited==set(player.tracks)
        print(mj.__version__,"verified",len(visited),"terminal poses")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group",choices=GROUPS)
    cli.add_argument("--policy",choices=POLICIES,default="fsm")
    cli.add_argument("--seed",type=int)
    cli.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    cli.add_argument("--assets",type=Path,default=ASSETS)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    tracks = load()
    group = args.group or next((g for g in GROUPS if (g,args.seed,args.policy) in tracks),"pA")
    try:
        browser = Browser(tracks,group,args.seed,args.policy,args.speed)
    except ValueError as error:
        cli.error(str(error))
    show(browser,args.assets,args.check)
