"""10i–l. Native MuJoCo playback of immutable physical recordings. No live inference."""
import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from phase09_adapt_grid_archive import load as grid, BATCHES
from phase09_adapt_archive import verify
from phase10_hybrid_archive import load, csv_rows, OUT
from phase10_hybrid_protocol import BASE,RESIDUAL,MIX,ADDITIONAL
import phase10_routes_archive as routes
import phase10_jaw_archive as jaw
from phase10_viewer import ASSETS, SPEEDS, Display, Viewer, passed, show


def records():
    tracks = {}
    def add(key,d):
        assert key not in tracks
        tracks[key] = d
        d.setdefault("readings",[])
        d.setdefault("actions",[])
        d["steps_by_frame"] = {int(a["frame"]):a for a in d["actions"] if a.get("frame")}
    for tag in ("control","diffusion","residual","selector","pilot","scale"):
        if (OUT/(tag+"_run.json")).is_file():
            for (g,s,k),d in load(tag).items():
                add(("10l_"+g if tag!="pilot" else "10l_dev",s,k),d)
    for batch in BATCHES:
        for (g,s,k),d in grid(batch).items():
            add(("gpu_test",s,k),d)
    for d in jaw.load().values():
        m = d["meta"]
        group = "10i_"+m["split"]
        if m["split"]=="fault":
            group += "_"+m["fault"]
        add((group,int(m["seed"]),m["policy"]),d)
    for (g,s,k),d in load("choice").items():
        add(("10j_"+d["meta"]["subset"],s,k),d)
    walls = {r["track"]:r for r in csv_rows(routes.OUT/"clearances.csv")}
    with ZipFile(routes.FIG/"replay.zip") as z:
        for r in csv_rows(routes.OUT/"trials.csv"):
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                d = dict(f)
            verify(r,d)
            add(("10k_"+r["group"],int(r["seed"]),"route_"+r["policy"]),
                dict(**d,meta=r,wall=walls.get(r["track"])))
    return tracks


def best(tracks):
    def priority(key):
        g,s,k = key
        success = passed(tracks[key])
        def gained(control):
            original = tracks.get((g,s,control))
            return original is not None and not passed(original)
        active = k in (*RESIDUAL,*MIX,"transfer",*ADDITIONAL)
        return (success and g.startswith("10l_") and g!="10l_dev" and active,
                success, gained("E"), gained("A"), gained("transfer"), gained("scratch"),
                k=="hybrid",k in RESIDUAL,k=="select",tracks[key]["meta"].get("choice")=="transfer",
                success and s==3304004 and k=="diffusion_full_17_43_jaw",
                success, -s)
    return max(tracks,key=priority)


class RecordedDisplay(Display):
    def annotate(self,scene,player):
        super().annotate(scene,player)
        pads = [self.m.geom(name).id for name in ("left_pad","right_pad")]
        player.gap = self.mj.mj_geomDistance(self.m,self.d,*pads,.12,None)*1000


class HybridViewer(Viewer):
    gap = None

    @property
    def methods(self):
        order = (*BASE,*RESIDUAL,*MIX,*ADDITIONAL,"classical","expert","jaw_full","route_E")
        return sorted(super().methods,key=lambda k:(order.index(k) if k in order else len(order),k))

    @property
    def demo(self):
        return "FTW-=I [] RGLVPJHABSONYQQKK.X"+"X`"*len(self.tracks)+"OX/"

    def select(self,g,s,k):
        super().select(g,s,k)
        self.gap = None
        self.compare = next((self.tracks[g,s,b] for b in ("E","expert","route_E","classical")
                             if (g,s,b) in self.tracks), self.compare)

    def key(self,k):
        if k=="O":
            self.select(*best(self.tracks))
        elif k=="Q":
            keys = sorted(x for x in self.tracks if x[0].startswith("10i_fault"))
            self.select(*keys[(keys.index(self.track_key)+1)%len(keys) if self.track_key in keys else 0])
        elif k=="U":
            self.note = "No stored depth snapshot"
        else:
            super().key(k)

    def overlay(self):
        labels = super().overlay()
        d,i = self.data,self.index
        m = d["meta"]
        left,right,footer = [x[2] for x in labels]
        if self.group=="10i_train":
            left = left.split("\nAudit")[0]+"\nTraining segment only"
        if m.get("choice") and "GRASP" in d["state"][:i+1]:
            left += "\nJaw choice   "+m["choice"]
            if self.policy in MIX:
                left += "  p="+"/".join(f"{v:.2f}" for v in json.loads(m["prob"]))
        a = d["steps_by_frame"].get(i)
        if self.gap is not None:
            right += f"\nFK pad gap  {self.gap:.2f} mm"
        if a and a.get("jaw_base"):
            right += f"\nJaw base {float(a['jaw_base']):.4f} rad   delta {1e3*float(a['jaw_delta']):+.3f} mrad"
            if int(a["applied"]):
                right += f"\nApplied {a['jaw_cmd'][:7]} rad"
            else:
                right += "\nBLOCKED"
        elif a and a.get("jaw_cmd"):
            right += f"\nJaw proposal  {float(a['jaw_cmd']):.4f} rad"
            if a.get("reference_cmd"):
                right += f"   reference {float(a['reference_cmd']):.4f}"
        if i==len(d["time"])-1 and d.get("wall") and d["wall"]["frame"]:
            w = d["wall"]
            left += f"\nForecast only   {w['first']}   frame {w['frame']}   wrist {w['first_wrist_mm'][:5]} mm"
        footer = footer.replace("U hold view  C depth  D cloud  . sensor","10k E original / K alternatives").replace("RECORDED","REPLAY ONLY")
        return [(None,j,v,"") for j,v in enumerate((left,right,footer))]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=ASSETS)
    p.add_argument("--seed",type=int)
    p.add_argument("--group")
    p.add_argument("--policy")
    p.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    p.add_argument("--check",action="store_true")
    p.add_argument("--play",action="store_true")
    args = p.parse_args()
    tracks = records()
    subset = {k:d for k,d in tracks.items() if (args.seed is None or k[1]==args.seed)
              and (not args.policy or args.policy==k[2]) and (not args.group or args.group==k[0])}
    if not subset:
        p.error("No matching physical recording.")
    player = HybridViewer(tracks,*best(subset),args.speed)
    player.assets = args.assets
    player.paused = not args.play
    print("Recorded Kaggle physics",player.track_key,"paused",player.paused,flush=True)
    show(player,args.assets,args.check,RecordedDisplay,"10i-l Hybrid | REPLAY")
