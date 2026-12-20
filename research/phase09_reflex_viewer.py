"""MuJoCo playback only. Never import model code, never send commands or advance physics."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from phase09_pair_viewer import Comparison,Cameras,ASSETS,SPEEDS,show,read,verify,key

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-reflex-v1"


def tracks(folders):
    bank,scenes={},{}
    for name in folders:
        folder=OUT/name
        decisions={}
        for a in read(folder/"decisions.csv"):
            decisions.setdefault(a["track"],{})[int(a["frame"])]=a
        with ZipFile(ROOT/"figures"/"phase09"/"reflex"/name/"replay.zip") as z:
            for r in read(folder/"trials.csv"):
                k=key(r)
                scene=(r["scene"],r["initial"],r["preclose"])
                if k in bank or scenes.setdefault(k[:2],scene)!=scene:
                    raise ValueError(k)
                with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as src:
                    d=dict(src)
                verify(r,d)
                a=decisions.get(r["track"],{})
                changed=[j for j,v in a.items() if v.get("decision")=="clear" and
                         ("1" in (v.get("intervention"),v.get("blend_change")))]
                bank[k]=dict(d,meta=r,actions=a,first=min(changed,default=None))
    return bank


class Display(Cameras):
    def frame(self,r,i):
        super().frame(r,i)
        pads=[self.m.geom(name).id for name in ("left_pad","right_pad")]
        r["gap"]=1000*self.mj.mj_geomDistance(self.m,self.d,*pads,1.,None)


def label(x,unit="",digits=2):
    return "--" if x is None or x=="" else f"{float(x):.{digits}f}"+unit


class Reflex(Comparison):
    # Development scenes contain actual before/after pairs. Frozen tests only contain safe policies.
    pairs=(
        ("narrow",3700003,"bc_A3","bc_real4367_jaw"),
        ("narrow",3700003,"act_A3","act_real4367_jaw"),
        ("narrow",3700003,"diffusion_C7_trace","diffusion_real4367_jaw"),
        ("narrow",3700003,"diffusion_B4","diffusion_real4367_jaw"),
        ("narrow",3700000,"diffusion_C1","diffusion_real4367_jaw"),
        ("narrow",3700003,"bc_D4","bc_real4367_jaw"),
        ("cube",3802007,"bc_A3_D4","fsm"),
        ("cube",3802007,"act_A3","fsm"),
        ("cube",3802002,"bc_A3_D4","fsm"),
    )

    @property
    def demo(self):
        return "FTWIGLCVPH []RZOOMK"+"QCOO,."*len(self.pairs)+len(self.tracks)*"X`"

    def key(self,k):
        self.note=""
        if k=="Q":
            for _ in self.pairs:
                self.example=(getattr(self,"example",-1)+1)%len(self.pairs)
                group,seed,method,other=self.pairs[self.example]
                if all((group,seed,m) in self.tracks for m in (method,other)):
                    self.select(group,seed,method)
                    self.modified=method
                    break
            else:
                self.note="No example pair"
        elif k=="O":
            if self.policy.endswith("_jaw") or self.policy=="fsm":
                self.compare(getattr(self,"modified","fsm"))
            else:
                self.modified=self.policy
                original=self.policy.split("_")[0]+"_real4367_jaw"
                self.compare(original if original in self.methods else "fsm")
        elif k=="C":
            first=self.data["meta"].get("first_touch")
            if first:
                self.elapsed=self.data["time"][min(len(self.data["time"])-1,(int(first)+19)//20)]
                self.paused=True
            else:
                self.note="No touch"
        elif k in ",.":
            self.paused=True
            self.elapsed=self.data["time"][min(len(self.data["time"])-1,max(0,self.index+(1 if k=="." else -1)))]
        elif k=="D":
            self.compare(self.methods[(self.methods.index(self.policy)+1)%len(self.methods)])
        else:
            super().key(k)

    def overlay(self):
        d,i=self.data,self.index
        r=d["meta"]
        def stamp(k):
            return int(r[k])/600 if r.get(k) else None
        first,pair,over=[stamp(k) for k in ("first_touch","first_pair","overload_step")]
        event=d["first"]
        cmd=d["command"][i-1,5] if i else None
        a=d["actions"].get(i-1,{})
        raw=a.get("raw",a.get("jaw_cmd"))
        left,right,load=d["sensor"][i-1] if i else (0,0,0)
        end=("HOME ok   Strict "+("yes" if int(r["strict_complete"]) else "no")
             if int(r["complete"]) else r["failure"]+" "+r["reason"])
        status=end if i==len(d["time"])-1 else "PAUSED" if self.paused else "PLAYING"
        clock=f"{self.elapsed:.3f} / {self.duration:.3f} s   {self.speed:g}x"
        n=a.get("noise_seed") or ("803" if self.policy.startswith("diffusion") else "--")
        mode=next((s for s in self.policy.split("_") if s in ("C4","C5","C6","C7")),"off")
        latest=a.get("latest",raw if mode=="off" else None)
        head=(f"9r-i..m  RECORDING    {self.group} #{self.seed}\n"
              f"{self.methods.index(self.policy)+1}/{len(self.methods)}   {self.policy}\n"
              f"{clock}    {d['state'][i]}\n{status}\n"
              f"RNG {n}    offset {a.get('pos','--')}   ensemble {mode} x{a.get('members','--')}\n"
              f"First edit {label(None if event is None else event/30,' s',3)}    "
              f"blend {a.get('blend_change','--')}   jaw {a.get('intervention','--')}\n{self.note}")
        remain=None if over is None else max(0,over-self.elapsed)*1000
        detail=(f"Jaw rad   model {label(latest,'',4)}   sent {label(cmd,'',4)}\n"
                f"Before jaw filter {label(raw,'',4)}\n"
                f"Actual {d['q'][i,5]:.4f}    opening {d['gap']:.2f} mm\n"
                f"Pads L/R  {left:.2f} / {right:.2f} N    bin {load:.2f} N\n"
                f"Touch {label(first,' s',4)}    both {label(pair,' s',4)}\n"
                f"Overload {label(over,' s',4)}    in {label(remain,' ms',1)}\n"
                f"Trial peak  push {label(r.get('prelift_push_mm'),' mm')}    drift {label(r.get('grip_drift_mm'),' mm')}")
        footer=("Q examples    O compare    D next (same time)    Z next (restart)    M FSM    A/S seed    B group\n"
                "G grasp    C touch    L lift    V carry    P place    H home    ,/. frame    K TCP    Y/N success/fail\n"
                "Space play/pause    R restart    [ ] speed    X end    F/T/I/W camera    ESC close")
        return [(None,j,text,"") for j,text in enumerate((head,detail,footer))]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs",nargs="*")
    cli.add_argument("--assets",type=Path,default=ASSETS)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--policy")
    cli.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    bank=tracks(args.jobs or [p.parent.name for p in sorted(OUT.glob("*/trials.csv"))])
    match=next((k for k in bank if (args.seed is None or args.seed==k[1]) and
                (not args.policy or args.policy==k[2])),None)
    if match is None:
        cli.error("No matching recording")
    show(Reflex(bank,*match,args.speed),args.assets,args.check,Display,"9r-i..m | Frozen policies")
