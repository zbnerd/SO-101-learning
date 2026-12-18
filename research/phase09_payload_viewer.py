"""Phase 9q-g Kaggle CPU replay. No simulation updates, no inference, no dispatch."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from phase09_range_viewer import Browser,ASSETS,SPEEDS,show
from phase09_sight_viewer import Cameras
from phase09_payload_archive import load
from phase09_payload_protocol import POLICIES,TEST

VIEWS = ("minus","top","plus")
PALETTE = np.array([[18,27,43],[96,161,207],[244,177,49],[234,70,76],[66,229,168]],np.uint8)


def best(tracks):
    def priority(item):
        g,s,k = item
        m = tracks[item]["meta"]
        prior = tracks.get((g,s,"B"),tracks[item])["meta"]
        sensor = prior.get("view") or "minus"
        duplicate = int(prior.get(sensor+"_raw") or 0)>0 and not int(m.get(sensor+"_kept") or 0)
        return (int(m["complete"]),not int(prior["complete"]),
                prior["reason"]=="plan_budget",duplicate,int(m["strict_complete"]),
                s>=min(TEST.values()),g in ("cube","bin","both"),k=="E",k=="D",int(m["steps"]),-s)
    return max((key for key in tracks if key[2] not in "AB"),key=priority,
               default=max(tracks,key=priority))


def colors(mask):
    return np.select([mask&4>0,mask&8>0,mask&2>0,mask&1>0],[3,4,2,1],default=0)


def cloud(data,k):
    labels = data[k+"_mask"]
    y,x = np.nonzero(labels>=2)
    height,width = labels.shape
    scale = 2*np.tan(np.deg2rad(data[k+"_fov"])/2)/height
    ray = np.column_stack(((x-(width-1)/2)*scale,((height-1)/2-y)*scale,-np.ones(len(x))))
    xyz = data[k+"_origin"]+(ray@data[k+"_rotation"].T)*data[k+"_z_pts"][:,None]
    return xyz,colors(labels[y,x])


class Display(Cameras):
    def inset(self,rect,ctx,p):
        if not p.mask or rect.width<840 or rect.height<500 or p.depth_key is None:
            return
        d,k = p.data,p.depth_key
        mask = d[k+"_mask"]
        depth = d[k+"_z"].astype(float)
        if p.full is not None:
            if getattr(self,"cached",None)!=p.track_key:
                with ZipFile(p.full) as z:
                    name = d["meta"]["track"]+".depth.npz"
                    with np.load(BytesIO(z.read(name)),allow_pickle=False) as raw:
                        # A full-resolution source must be from this exact decision.
                        for v in VIEWS:
                            np.testing.assert_array_equal(raw[v+"_mask"],d[v+"_mask"])
                            np.testing.assert_array_equal(raw[v+"_z"][::3,::3].astype("f2"),d[v+"_z"])
                        self.raw = {v:raw[v+"_z"] for v in VIEWS}
                    self.cached = p.track_key
            depth = self.raw[k]
        else:
            depth = depth.repeat(3,0).repeat(3,1)[:mask.shape[0],:mask.shape[1]]
        grey = np.clip((1-depth)*350+20,0,255).astype(np.uint8)
        pixels = (np.repeat(grey[...,None],3,axis=2) if p.mask==1 else PALETTE[colors(mask)])
        self.mj.mjr_drawPixels(np.ascontiguousarray(pixels[::-1]).ravel(),None,
            self.mj.MjrRect(12,rect.height//2-96,256,192),ctx)

    def annotate(self,scene,p):
        super().annotate(scene,p)
        k = p.depth_key
        if not k or not p.box:
            return
        mj = self.mj
        def insert(kind,size,point,color):
            if scene.ngeom<scene.maxgeom:
                mj.mjv_initGeom(scene.geoms[scene.ngeom],kind,np.asarray(size,float),point,
                    np.eye(3).ravel(),np.asarray(color,np.float32))
                scene.ngeom += 1
        for x,y,rx,ry,h in p.data[k+("_raw" if p.box==1 else "_kept")]:
            insert(mj.mjtGeom.mjGEOM_BOX,[rx,ry,h/2],np.array([x,y,h/2]),[.9,.14,.2,.45])
        xyz,labels = cloud(p.data,k)
        for pt,label in zip(xyz,labels):
            if p.box==1 or label==3:
                insert(mj.mjtGeom.mjGEOM_SPHERE,[.0014]*3,pt,[*(PALETTE[label]/255),.9])


class Viewer(Browser):
    start_camera = "F"
    trace = False
    mask = 2
    box = 0
    full = None
    view = "minus"

    def seeds(self,group):
        return sorted({s for g,s,k in self.tracks if g==group})

    def select(self,group,seed,policy):
        super().select(group,seed,policy)
        previous = self.tracks.get((self.group,self.seed,"B"),self.data)["meta"]
        self.view = previous.get("view") or "minus"
        self.paused = True

    @property
    def depth_key(self):
        if self.view+"_mask" not in self.data:
            return None
        when = next((float(x["stamp"]) for x in reversed(self.data["readings"])
                     if x["state"]=="VERIFY_DESTINATION"),np.inf)
        return self.view if self.elapsed+1e-5>=when else None

    def key(self,k):
        self.note = ""
        if k in "1234567":
            policy = list(POLICIES)[int(k)-1]
            if (self.group,self.seed,policy) in self.tracks:
                self.select(self.group,self.seed,policy)
            else:
                self.note = "Withheld before independent evaluation"
        elif k=="B":
            groups = [g for g in (*TEST,"old","link") if self.seeds(g)]
            self.select(groups[(groups.index(self.group)+1)%len(groups)],None,self.policy)
        elif k=="O":
            self.select(*best(self.tracks))
        elif k=="M":
            self.trace = not self.trace
        elif k=="C":
            self.mask = (self.mask+1)%3
        elif k=="D":
            self.box = (self.box+1)%3
        elif k=="U":
            self.view = VIEWS[(VIEWS.index(self.view)+1)%3]
        elif k=="Z":
            frames = [x for x in self.data["readings"] if x["state"]=="VERIFY_DESTINATION"]
            if frames:
                self.elapsed,self.paused = min(self.duration,float(frames[-1]["stamp"])),True
            else:
                self.note = "No post-lift observation"
        else:
            super().key(k)

    @property
    def demo(self):
        self.select(*best(self.tracks))
        script = "ZDDUCCCMT-=IFW []GLVPJHRM"
        groups = [g for g in (*TEST,"old","link") if self.seeds(g)]
        self.select(groups[0],None,self.policy)
        for group in groups:
            for seed in self.seeds(group):
                script += "1X2X3X4X5X6X7XS"
            script += "B"
        return script+"OZDDUCCC"

    def overlay(self):
        r,i = self.data,self.index
        m = r["meta"]
        status = "PAUSED" if self.paused else "PLAYING"
        if i==len(r["time"])-1:
            status = "COMPLETE" if int(m["complete"]) else m["failure"]+" / "+m["reason"]
        last = next(x for x in reversed(r["readings"]) if float(x["stamp"])<=self.elapsed+1e-5)
        left = (f"9q-g   {self.group} #{self.seed}    {self.policy}   {POLICIES[self.policy]}\n"
                f"{r['state'][i]}     {self.elapsed:.2f} / {self.duration:.2f} s    {self.speed:g}x\n"
                f"{status}\nView   {last['selected'] or 'top'}   {last['why']}")
        l,f,z = r["sensor"][i-1] if i else (0.,0.,0.)
        right = f"Pad  {l:.2f} / {f:.2f} N    Load  {z:.2f} N    Jaw  {r['q'][i,5]:.3f} rad"
        right += "\nCube XYZ (audit)   %.0f  %.0f  %.0f mm"%tuple(r["cube"][i,:3]*1000)
        if last.get("x"):
            right += "\nBin XY (est)   %.1f  %.1f mm"%(float(last["x"])*1000,float(last["y"])*1000)
        k = self.depth_key
        if k:
            raw,ret = len(r[k+"_raw"]),len(r[k+"_kept"])
            gate = m.get("filter_gate") if self.policy!="B" else "shadow only"
            left += (f"\nHold snapshot   {k}    {raw} -> {ret} boxes   {gate}\n"
                     f"Forecast   {m.get('forecast') or '-'}   Layer   {('off','before','after')[self.box]}")
            val = m.get("min_mm") or m.get("start_mm")
            if self.mask==1:
                right += "\nHold depth   "+("256 x 192" if self.full else "1/3 preview")
            if val:
                label = "Route" if m.get("min_mm") else "Start"
                right += f"\n{label} margin   {float(val):.1f} mm"
        legend = ("Hold snapshot   Blue arm   Amber estimate   Green duplicate   Red unknown"
                  if k else "Z   Jump to post-lift observation")
        keys = ("1-7 policy   B group   A/S seed   Y/N pass/fail   O recovered   Space play   R restart   [ ] speed   X end\n"
                "T top   W wrist   F free   I front   U sensor   C depth/mask   D cloud + boxes   M command / TCP\n"
                "G grip   L lift   V carry   P place   J verify   H HOME     |     KAGGLE RECORDING / NO LIVE POLICY")
        return [(None,0,left,""),(None,1,right,""),(None,2,(self.note or legend)+"\n"+keys,"")]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full",type=Path,help="optional same-version mounted full.zip for native depth")
    cli.add_argument("--assets",type=Path,default=ASSETS)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--play",action="store_true")
    cli.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--policy",choices=POLICIES)
    args = cli.parse_args()
    tracks = load()
    g,s,k = best(tracks)
    if args.seed is not None:
        (g,s), = {(g,s) for g,s,m in tracks if s==args.seed}
    player = Viewer(tracks,g,s,args.policy or k,args.speed)
    player.paused = not args.play
    player.full = args.full
    print("Kaggle replay",player.track_key,"paused",player.paused,flush=True)
    show(player,args.assets,args.check,Display,"9q-g Payload")
