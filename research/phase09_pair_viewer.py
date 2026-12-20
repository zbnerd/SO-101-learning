"""9r-g Ubuntu MuJoCo recording viewer. No live commands, inference or generated motions."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from phase09_range_archive import read, key, verify
from phase09_range_viewer import ASSETS, Browser, SPEEDS, show
from phase09_sight_viewer import Cameras


def tracks(folders):
    bank, scenes = {}, {}
    for folder in folders:
        archive = folder/"replay.zip"
        if not archive.is_file() and folder.parent.name == "phase09-pair-v1":
            archive = folder.parents[2]/"figures"/"phase09"/"pair"/folder.name/"replay.zip"
        with ZipFile(archive) as bundle:
            for row in read(folder/"trials.csv"):
                k = key(row)
                if k in bank:
                    raise ValueError(f"Duplicate recording {k}")
                with np.load(BytesIO(bundle.read(row["track"]+".npz")), allow_pickle=False) as npz:
                    data = dict(npz)
                verify(row, data)
                scene = (row["initial"],row["scene"],row["shape"])
                if not all(scene) or scenes.setdefault(k[:2],scene)!=scene:
                    raise ValueError(f"Different starting states {k}")
                bank[k] = dict(data,meta=row)
    if not bank:
        raise ValueError("No verified recordings")
    return bank


class Comparison(Browser):
    start_camera = "F"
    trace = True
    mask = False

    def select(self, group, seed, policy):
        super().select(group,seed,policy)
        self.paused = True

    @property
    def methods(self):
        return sorted(k for g,s,k in self.tracks if (g,s)==(self.group,self.seed))

    @property
    def demo(self):
        return "FTWIGLVPH []RZZOODDM"+"X`"*len(self.tracks)

    def compare(self, policy):
        """Pause at the same physical time, or the other trial's terminal frame."""
        if policy not in self.methods:
            self.note = "No matching recording"
            return
        elapsed = self.elapsed
        self.select(self.group,self.seed,policy)
        self.elapsed = min(elapsed,self.duration)

    def key(self,k):
        self.note = ""
        if k=="Z" or k in "123456789":
            index = (self.methods.index(self.policy)+1)%len(self.methods) if k=="Z" else int(k)-1
            if index<len(self.methods):
                self.select(self.group,self.seed,self.methods[index])
            else:
                self.note = "No recording for this choice"
        elif k=="O":
            old,new = ("real34","real4367") if "real34" in self.policy else ("real4367","real34")
            self.compare(self.policy.replace(old,new) if old in self.policy else "diffusion_real4367_jaw")
        elif k=="D":
            base = self.policy.split("_")[0]
            scope = "jaw" if self.policy.endswith("_direct") else "direct"
            self.compare(f"{base}_real4367_{scope}")
        elif k=="M":
            self.compare("fsm")
        elif k in "SANY":
            choices = sorted(p for p in self.tracks if p[0]==self.group and p[2]==self.policy)
            sign = -1 if k=="A" else 1
            for i in range(1,len(choices)+1):
                target = choices[(choices.index(self.track_key)+sign*i)%len(choices)]
                if k in "AS" or bool(int(self.tracks[target]["meta"]["complete"]))==(k=="Y"):
                    self.select(*target)
                    return
            self.note = "No matching outcome"
        elif k=="B":
            groups=sorted({g for g,_,_ in self.tracks})
            nxt=groups[(groups.index(self.group)+1)%len(groups)]
            self.select(*min((p for p in self.tracks if p[0]==nxt),key=lambda p:(p[2]!=self.policy,p)))
        elif k=="`":
            keys=list(self.tracks)
            self.select(*keys[(keys.index(self.track_key)+1)%len(keys)])
        elif k=="K":
            self.trace=not self.trace
        else:
            super().key(k)

    def overlay(self):
        d,i=self.data,self.index
        m=d["meta"]
        end=i==len(d["time"])-1
        line="PAUSED" if self.paused else "PLAYING"
        if end:
            line="COMPLETE / HOME" if int(m["complete"]) else f'{m["stop"]} {m["failure"]} {m["reason"]}'
        left=(f"9r-g REPLAY   {self.group}  #{self.seed}   {self.policy}\n"
              f"{d['state'][i]}   {self.elapsed:.2f}/{self.duration:.2f} s   {self.speed:g}x   {line}\n"
              f"Policy {self.methods.index(self.policy)+1}/{len(self.methods)}    {self.note}")
        targets=d["command"][i-1] if i else [None]*6
        right=["Axis        Target     Actual (deg)"]
        for name,t,q in zip(("Base","Shoulder","Elbow","Pitch","Roll","Jaw"),targets,d["q"][i]):
            val="--" if t is None else f"{np.degrees(t):.2f}"
            right.append(f"{name:9s} {val:>8}   {np.degrees(q):8.2f}")
        right.append(f"Jaw {d['q'][i,5]:.4f} rad")
        if i:
            l,r,load=d["sensor"][i-1]
            right.append(f"Pads {l:.2f} / {r:.2f} N\nLoad {load:.2f} N")
        footer=("O 34/4367   D jaw/direct   M FSM   Z policy   B group   A/S seed   Y/N outcome\n"
                "G/L/V/P/H stage   Gold target TCP / cyan actual\n"
                "Space pause   R restart   [ ] speed   X end   F/T/I/W camera   K target/actual TCP")
        return [(None,j,text,"") for j,text in enumerate((left,"\n".join(right),footer))]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders",nargs="+",type=Path)
    cli.add_argument("--assets",type=Path,default=ASSETS)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--policy")
    cli.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    bank=tracks(args.folders)
    match=next((k for k in bank if (args.seed is None or args.seed==k[1]) and
                (not args.policy or args.policy==k[2])),None)
    if match is None:
        cli.error("No matching recording")
    show(Comparison(bank,*match,args.speed),args.assets,args.check,Cameras,"9r-g | Recorded physics")
