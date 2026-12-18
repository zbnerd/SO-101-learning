"""9q replay of saved physics. No policy, controller, or physics stepping."""
import argparse
import numpy as np
from pathlib import Path

from phase09_range_viewer import ASSETS, RangeDisplay, Browser, show, MARKS, SPEEDS
from phase09_sight_protocol import METHODS, START
from phase09_sight_archive import load, example

GROUPS = (*START,"old","link")


class Cameras(RangeDisplay):
    def annotate(self,scene,player):
        """FK only, applied targets and encoder traces. No physics or policy calls."""
        if not player.trace:
            return
        mj = self.mj
        if getattr(self,"drawn",None)!=player.track_key:
            self.drawn = player.track_key
            self.paths = []
            d = mj.MjData(self.m)
            pads = [self.m.geom(k).id for k in ("left_pad","right_pad")]
            for key in ("command","q"):
                xy = []
                for q in player.data[key][::4]:
                    d.qpos[self.qa] = q
                    mj.mj_fwdPosition(self.m,d)
                    xy.append(d.geom_xpos[pads].mean(axis=0))
                self.paths.append(xy)
        for pts,color in zip(self.paths,([1.,.64,.08,.85],[.08,.8,.95,.9])):
            for a,b in zip(pts,pts[1:]):
                if np.linalg.norm(a-b)<.0001 or scene.ngeom>=scene.maxgeom:
                    continue
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_LINE,np.zeros(3),a,np.eye(3).ravel(),
                                np.asarray(color,np.float32))
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_LINE,2.,a,b)
                scene.ngeom += 1

    def inset(self,rect,ctx,player):
        if not player.mask or rect.height<480 or rect.width<840:
            return
        mask = player.latest(mask=True)["silhouettes"]
        labels = np.frombuffer(mask.encode("ascii"),np.uint8).reshape(48,64)-48
        colors = np.array([[233,239,244],[47,76,124],[245,106,21],[148,57,100]],np.uint8)
        pixels = colors[labels[::-1]].repeat(3,axis=0).repeat(3,axis=1)
        self.mj.mjr_drawPixels(pixels.ravel(),None,self.mj.MjrRect(12,rect.height//2-72,192,144),ctx)

    def camera(self,cam,k):
        if k=="I":
            cam.type = self.mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = self.m.camera("front").id
        elif k in "T-=":
            self.m.camera("top").pos[1] = dict(zip("T-=",(0.,-.17,.17)))[k]
            super().camera(cam,"T")
        else:
            super().camera(cam,k)


class Viewer(Browser):
    start_camera = "T"
    mask = True
    trace = False

    def latest(self,mask=False):
        return next(r for r in reversed(self.data["readings"])
                    if float(r["stamp"])<=self.elapsed+1e-5 and (not mask or r["silhouettes"]))

    def seeds(self,group):
        return sorted(s for g,s,k in self.tracks if g==group and k=="A")

    def select(self,group,seed,policy):
        super().select(group,seed,policy)
        self.paused = True

    def key(self,k):
        if k=="C":
            self.mask = not self.mask
        elif k=="M":
            self.trace = not self.trace
        elif k in "12345":
            self.select(self.group,self.seed,list(METHODS)[int(k)-1])
        elif k=="B":
            groups = [g for g in GROUPS if self.seeds(g)]
            self.select(groups[(groups.index(self.group)+1)%len(groups)],None,self.policy)
        elif k=="O":
            self.select(*example(self.tracks))
        elif k in "SANY []RX" or k in MARKS:
            super().key(k)

    @property
    def demo(self):
        groups = [g for g in GROUPS if self.seeds(g)]
        self.select(groups[0],None,"A")
        return "MT-=IFWCM []GLVPJHR"+"".join("1X2X3X4X5XS"*len(self.seeds(g))+"B"
                                         for g in groups)+"O"

    def overlay(self):
        r,i = self.data,self.index
        m = r["meta"]
        end = i==len(r["time"])-1
        status = "PAUSED" if self.paused else "PLAYING"
        if end:
            status = "HOME / COMPLETE" if int(m["complete"]) else f"STOP   {m['failure']} / {m['reason']}"
        last = self.latest()
        xy = ("%.1f, %.1f mm"%(float(last["x"])*1000,float(last["y"])*1000)
              if last["x"] else "unconfirmed")
        p = r["sensor"][i-1] if i else (0.,0.,0.)
        group = "DEV" if self.group=="link" else self.group
        left = (f"9q   {group}   #{self.seed}   {self.policy}   {METHODS[self.policy]}\n"
                f"{r['state'][i]}    {self.elapsed:.2f} / {self.duration:.2f} s    {self.speed:g}x\n"
                f"{status}\nHOME   {r['readings'][0]['top']}    Moves   {last['attempt']}\n"
                f"Bin   {last['selected'] or 'top'}   {last['why']}   {xy}")
        confidence = last.get("conf","")
        if confidence:
            left += f"   conf {float(confidence):.2f}"
        right = (f"Pan   {r['q'][i,0]:+.3f} rad     Jaw   {r['q'][i,5]:.3f} rad\n"
                 f"Pads L / R   {p[0]:.2f} / {p[1]:.2f} N   Floor   {p[2]:.2f} N\n"
                 "Cube XYZ (audit)   %.0f  %.0f  %.0f mm"%tuple(r["cube"][i,:3]*1000))
        if i:
            both,up,seat,_ = r["audit"][i-1]
            right += "\n"+("Lifted" if up else "Bilateral grip" if both else "Seated" if seat else "No grip")
        if m["x_est"] and "DESCEND" in r["state"][:i+1]:
            right += "\nTarget XY   %.1f  %.1f mm"%(float(m["x_est"])*1000,float(m["y_est"])*1000)
        if end:
            right += f"\nPhysical seat   {m['physical']}    HOME   {m['home']}    Strict   {m['strict_complete']}"
        legend = ("C  Last top scan   blue arm / orange rim" if self.mask else "C  Scan") + (
            "     M  Gold command / cyan measured TCP" if self.trace else "     M  TCP paths")
        keys = ("1 FSM   2 Active   3 Multi-view   4 Both   5 Both + search    |    O demo   B group   A/S seed   Y/N pass/fail"
                "\nT top    - / = side    I front    W wrist    F free    |    Space play/pause    R restart    [ ] speed    X end"
                "\nG grip    L lift    V carry    P place    J verify    H HOME    |    KAGGLE PHYSICS REPLAY   /   NO LIVE INFERENCE")
        return [(None,0,left,""),(None,1,right,""),(None,2,(self.note or legend)+"\n"+keys,"")]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets",type=Path,default=ASSETS)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--play",action="store_true")
    cli.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--policy",choices=METHODS)
    args = cli.parse_args()
    records = load()
    g,s,k = example(records)
    if args.seed is not None:
        matches = [(g,s) for g,s,p in records if s==args.seed and p=="A"]
        if not matches:
            cli.error("No paired recording at this seed")
        (g,s), = matches
    player = Viewer(records,g,s,args.policy or k,args.speed)
    player.paused = not args.play
    print("Kaggle replay",player.track_key,"paused",player.paused,flush=True)
    show(player,args.assets,args.check,Cameras,"9q Active perception")
