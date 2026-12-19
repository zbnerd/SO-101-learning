"""Native MuJoCo replay. Reads verified Kaggle recordings, no action or physics dispatch."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from phase09_range_viewer import ASSETS, Browser, SPEEDS, show
from phase09_payload_viewer import Display, Viewer as Base
import phase10_archive as archive
from phase10_reward import trace, Ledger

NAMES = {"A":"Classic FSM","D":"Multi-view FSM","E":"Forecast FSM",
         "P":"Observation PPO","K":"PPO + rescan + route bandit","T":"Real + sim Diffusion jaw",
         "R":"Residual PPO","G":"Residual BC","H":"Goal BC history",
         "F":"ACT 100 jaw","B":"BC 100 jaw","I":"Diffusion 100 jaw",
         "O":"Visibility rule","Q":"PPO + rescan","J":"PPO + ACT jaw","L":"PPO + Diffusion jaw"}
NAMES.update(U="Rule + rescan",V="Rule + rescan + fixed routes",X="PPO + rescan + fixed routes")
ORDER = "ADEOPQKTRGHFBIJLUVX"
SHORTCUTS = "1234567890E,;'\\"
MISSED = set(json.loads(Path(__file__).with_name("phase10_regression.json").read_text())["failed"])


def records():
    import phase09_adapt_archive as adapt
    import phase10_residual_archive as residual
    data = {("dev" if 3404000<=s<3404008 else g,s,k):d
            for (g,s,k),d in archive.load(include_development=True).items()}
    def merge(batch,group):
        for (g,s,k),d in batch.items():
            key = (group or g,s,k)
            if key in data:
                # In 9r the classical reference is listed in both paired analyses.
                assert data[key]["meta"]["sha256"]==d["meta"]["sha256"]
            else:
                data[key] = d
    if (adapt.OUT/"runs.json").exists():
        merge(adapt.load(),"adapt")
        if (adapt.OUT/"factor_trials.csv").exists():
            merge(adapt.load("factor"),"adapt")
    for name,mode in (("matched",False),("matched_repeat",True),("matched_seeds","seeds")):
        if (adapt.OUT/(name+"_run.json")).exists():
            from phase09_adapt_matched_archive import load as matched
            for (g,s,k),d in matched(mode).items():
                # v3/v4 test scenes share identical scene and pre-handoff fingerprints.
                # Preserve the distinct reproductions of the six development scenes.
                group = "dose" if 3303000<=s<3303024 else name
                merge({(group,s,k):d},None)
    if (adapt.OUT/"grid_dev_run.json").exists():
        from phase09_adapt_grid_archive import load as grid, BATCHES
        merge(grid("dev"),"gpu_dev")
        for batch in BATCHES:
            if (adapt.OUT/f"grid_{batch}_run.json").exists():
                merge(grid(batch),"gpu_test")
    for key,d in residual.load().items():
        g,s,k = key
        data[d["meta"]["split"],s,k] = d
    requested = {s for g,s,k in data if 3171000<=s<=3174029}
    if requested:
        from phase09_payload_archive import load
        merge({key:d for key,d in load().items() if key[1] in requested and key[2] in "ADEG"},None)
    return data


def passed(data):
    return bool(int(data["meta"]["complete"]))


def best(tracks):
    def priority(key):
        g,s,k = key
        d = tracks[key]
        old = tracks.get((g,s,"A"))
        seven_failed = s in MISSED and k=="K" and old is not None
        return (passed(d),g!="dev",seven_failed,old is not None and not passed(old),k in ("K","P","Q"),s>=3411000,
                bool(d["meta"].get("rescan")),k=="K",int(d["meta"]["strict_complete"]),-s)
    return max(tracks,key=priority)


def timeline(d):
    """Receipts are post-hoc. Never credit sensor confirmation before RETURN_HOME."""
    m = d["meta"]
    states = list(d["state"])
    pos = np.zeros(len(states))
    for event in trace(m)[:-1]:
        mark = event["state"]
        if mark=="VERIFY_PLACEMENT":
            mark = "RETURN_HOME"
        if mark in states:
            pos[states.index(mark):] += event["progress"]
    # Instantaneous states can fall between recorded servo frames.
    for name,following in (("ESTIMATE_POSE","APPROACH"),("PLAN_GRASP","APPROACH"),
                           ("VERIFY_GRASP","LIFT"),("VERIFY_DESTINATION","TRANSPORT"),
                           ("VERIFY_FREE_SPACE","PLACE")):
        if name not in states and following in states:
            for event in trace(m)[:-1]:
                if event["state"]==name:
                    pos[states.index(following):] += event["progress"]
    pos[0] = pos[-1] = 0.
    end = trace(m)[-1]
    if m.get("reward_label")=="correct_stop":
        end = Ledger().step(0,"correct_stop")
    progress = np.diff(pos,prepend=0.)
    reward = progress.copy()
    reward[-1] += end["terminal"]-sum(end["costs"].values())
    return reward,reward.cumsum(),progress,end


class Viewer(Base):
    mask = 0
    fleet = None

    def select(self,group,seed,policy):
        Browser.select(self,group,seed,policy)
        self.view = self.data["meta"].get("view") or "top"
        self.paused = True
        self.rewards = timeline(self.data)
        self.compare = self.tracks.get((group,seed,"A")) or self.tracks.get((group,seed,"classical"))

    @property
    def methods(self):
        return sorted((k for g,s,k in self.tracks if (g,s)==(self.group,self.seed)),
                      key=lambda k:ORDER.index(k) if k in ORDER else 99)

    def key(self,k):
        self.note = ""
        key = self.track_key
        if k=="`":
            keys = list(self.tracks)
            self.select(*keys[(keys.index(key)+1)%len(keys)])
        elif k in SHORTCUTS+"Z":
            methods = self.methods
            j = (methods.index(self.policy)+1)%len(methods) if k=="Z" else SHORTCUTS.index(k)
            if j<len(methods):
                self.select(self.group,self.seed,methods[j])
            else:
                self.note = "No matching recording"
        elif k=="B":
            groups = sorted({g for g,s,p in self.tracks})
            group = groups[(groups.index(self.group)+1)%len(groups)]
            self.select(*next(x for x in self.tracks if x[0]==group))
        elif k in "ASNY":
            candidates = sorted(x for x,d in self.tracks.items()
                                if x[0]==self.group and x[2]==self.policy)
            j = candidates.index(key)
            for i in range(1,len(candidates)+1):
                target = candidates[(j+(-i if k=="A" else i))%len(candidates)]
                if k in "AS" or passed(self.tracks[target])==(k=="Y"):
                    self.select(*target)
                    break
            else:
                self.note = "No matching recording in this group"
        elif k=="O":
            self.select(*best(self.tracks))
        elif k=="Q":
            keys = [x for x in self.tracks if x[0]=="fault" and x[2]=="R"]
            if keys:
                keys.sort()
                self.select(*keys[(keys.index(key)+1)%len(keys) if key in keys else 0])
            else:
                self.note = "No fault record"
        elif k==" " and not self.duration:
            self.note = "No physical motion was authorized. Try Y or Z."
        elif k=="M":
            if self.fleet is None or self.fleet.poll() is not None:
                self.fleet = subprocess.Popen([sys.executable,
                    str(Path(__file__).with_name("phase09_fleet_viewer.py")),"--assets",str(self.assets)])
            self.note = "9o object replay in separate window"
        elif k=="K":
            self.trace = not self.trace
        elif k=="U":
            super().key("Z")
        elif k==".":
            super().key("U")
        elif k=="/":
            self.paused,self.elapsed = True,0.
        else:
            super().key(k)

    @property
    def demo(self):
        return "FTW-=I [] RGLVPJHABSONYQQQKUC.DC.CD/K"+"X`"*len(self.tracks)+"OX/"

    def overlay(self):
        d,i = self.data,self.index
        m = d["meta"]
        state = d["state"][i]
        end = i==len(d["time"])-1
        name = NAMES.get(self.policy,self.policy)
        status = "PAUSED" if self.paused else "PLAYING"
        if end:
            status = ("COMPLETE  strict "+m["strict_complete"] if passed(d)
                      else m["stop"]+" "+m["failure"]+" "+m["reason"])
        left = (f"{self.group}  #{self.seed}   {name}\n"
                f"{state}   {self.elapsed:.2f} / {self.duration:.2f} s   {self.speed:g}x\n{status}")
        if self.compare and self.compare is not d:
            base = self.compare["meta"]
            left += "\nFSM comparator   "+("HOME" if passed(self.compare) else base["reason"])
        if m.get("withheld"):
            left += "\nDEVELOPMENT ONLY / withheld"
        if self.group.startswith("matched") or self.group=="dose":
            left += "\n9r Diffusion dose study   " + ("Test" if self.group=="dose" else "Dev")
        if self.group.startswith("gpu_"):
            scope = "classical" if self.policy=="classical" else self.policy.split("_43_")[1]
            left += f"\n9r saved CPU replay   {scope}   {m['learned']} applied frames"
        if m.get("action"):
            left += f"\nTop {'clear' if int(m['home_clear']) else 'unclear'}  ->  {m['action']}"
            if m.get("prob"):
                left += f"   p={float(m['prob']):.2f}   V={float(m['value']):.2f}"
            if m.get("rescan"):
                left += f"\nRecheck   {m['rescan']}  ->  {m.get('rescan_key') or 'unconfirmed'}"
            if m.get("route_action") and self.elapsed>=float(m["route_time"]):
                left += f"\nRoute priority {m['route_action']}   tried {m.get('final_method') or '-'}"
        if m.get("fault") and m["fault"]!="none":
            left += "\nFault  "+m["fault"]
        for part,u in (("lower","mm"),("close","mrad")):
            if m.get(part+"_delta") and self.elapsed>=float(m[part+"_time"]):
                left += f"\n{part}  {1000*float(m[part+'_delta']):+.3f} {u}   V={float(m[part+'_value']):.2f}"
        r,total,delta,final = self.rewards
        left += f"\nAudit   r={r[i]:+.2f}   sum={total[i]:+.2f}   dPhi={delta[i]:+.1f}"
        if end:
            left += (f"\nTerminal {final['terminal']:+}  time -{final['costs'].get('time',0):.2f}"
                     f"  residual -{final['costs'].get('residual',0):.2f}")
        pads = d["sensor"][i-1] if i else (0.,0.,0.)
        right = "Cube XYZ audit mm   %.0f  %.0f  %.0f"%tuple(1000*d["cube"][i,:3])
        right += "\nBin XY audit mm   %.0f  %.0f"%tuple(1000*d["bin"][:2])
        if m.get("x_est"):
            right += "\nInitial cube estimate mm   %.1f  %.1f"%(1000*float(m["x_est"]),1000*float(m["y_est"]))
        right += f"\nL / R   {pads[0]:.2f} / {pads[1]:.2f} N   floor {pads[2]:.2f} N"
        right += f"\nJaw {d['q'][i,5]:.3f} rad    {m['shape']}"
        if len(d["audit"]):
            both,lift,seated,at_home = d["audit"][i-1] if i else (False,)*4
            right += (f"\nFrame audit    pads {int(both)}   lift {int(lift)}"
                      f"   seated {int(seated)}   pose {int(at_home)}")
        if self.trace:
            right += "\nTCP    gold command / cyan recorded"
        if self.depth_key:
            right += f"\nHold snapshot  {self.view}   {('off','depth','mask')[self.mask]}"
            if m.get("min_mm"):
                right += f"   route {float(m['min_mm']):.1f} mm"
        if end:
            right += f"\nCollision {m['collision'] or '0'}   drop {m['drop'] or '0'}   HOME {m['home'] or '0'}"
            right += (f"\nSensor check {m.get('verified') or '0'}   strict {m['strict_complete'] or '0'}"
                      f"   retries {m.get('retries') or '0'}")
        methods = "  ".join((">" if label==self.policy else "")+key+" "+label
                              for key,label in zip(SHORTCUTS,self.methods))
        if len(self.methods)>len(SHORTCUTS):
            methods += "   Z next"
        if self.group.startswith("gpu_"):
            j = self.methods.index(self.policy)
            following = self.methods[(j+1)%len(self.methods)]
            methods = f"1 classical   Z next ({j+1}/{len(self.methods)})   {following}"
        bottom = (f"{self.note or methods}\nZ method   B group   A/S seed   O gain   Q fault   Y/N pass/fail   M objects   K paths\n"
                  "G grasp  L lift  V carry  P place  J settle  H home  U hold view  C depth  D cloud  . sensor\n"
                  "T top  W wrist  I front  F free  -/= side   Space play   R replay  / reset  [ ] speed  X end   |   RECORDED")
        return [(None,0,left,""),(None,1,right,""),(None,2,bottom,"")]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=ASSETS)
    p.add_argument("--seed",type=int)
    p.add_argument("--group",help="Restrict the initial selection, e.g. gpu_dev, gpu_test, dose, cube, fault")
    p.add_argument("--policy")
    p.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    p.add_argument("--check",action="store_true")
    p.add_argument("--play",action="store_true")
    args = p.parse_args()
    tracks = records()
    candidates = {k:d for k,d in tracks.items() if (args.seed is None or k[1]==args.seed)
                  and (args.policy is None or args.policy==k[2])
                  and (args.group is None or args.group==k[0])}
    if not candidates:
        p.error("No matching recording. A missing policy cannot be synthesized.")
    player = Viewer(tracks,*best(candidates),args.speed)
    player.assets = args.assets
    player.paused = not args.play
    print("Saved Kaggle physics",player.track_key,"paused",player.paused,flush=True)
    show(player,args.assets,args.check,Display,"Phase 10 | 9o + 9r")
