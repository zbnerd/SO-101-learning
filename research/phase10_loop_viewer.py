"""Paused Ubuntu MuJoCo replay. Reads reduced records only. No trainer, policy or mj_step."""
import argparse
from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import zlib
import numpy as np
import phase09_pitch_viewer as pitch
from phase09_pitch_yviewer import grouped
from phase10_loop_cpu import OUT, FIG, DEV, FINAL, digest, read, load

NAMES = dict(A="Classical FSM", B="9y G / T5", C="Whole + FSM", D="Whole + 9y G / T5")
PAIRS = dict(A="C",B="D",C="A",D="B")


def decode(row):
    bits = np.frombuffer(zlib.decompress(b64decode(row["mask"])), np.uint8)
    mask = np.unpackbits(bits).reshape(96,128).astype(bool)
    if int(mask.sum()) != int(row["area"]):
        raise ValueError("Mask area mismatch")
    return mask


def bank(dev=False):
    trials = {}
    table = load(DEV if dev else FINAL)
    post = OUT/("loop-proof" if dev else "loop-audit")
    overlays, distances, matches = (grouped(post, name) for name in ("masks","audit","instances"))
    for job in table["jobs"]:
        folder = OUT/job
        archive = FIG/job/"replay.zip"
        if digest(archive) != load(folder/"run.json")["sha256"]["replay.zip"]:
            raise ValueError("Replay checksum mismatch")
        fields = {k:grouped(folder,k) for k in ("views","choices","poses","angles","stages","observations","adoptions")}
        with ZipFile(archive) as z:
            for row in read(folder/"trials.csv"):
                name = row["track"]
                key = pitch.key(row)
                assert key not in trials
                with np.load(BytesIO(z.read(name+".npz")),allow_pickle=False) as d:
                    pitch.verify(row,d)
                    trials[key] = dict(d,meta=row, audit_min=next(iter(distances[name]),None),
                        matches=[o for o in matches[name] if o["matched"]=="1"],
                        rims={x["packet"]:x for x in overlays[name]},
                        masks={x["packet"]:decode(x) for x in overlays[name]},
                        **{k:values[name] for k,values in fields.items()})
    if len(trials) != (32 if dev else 480):
        raise ValueError("Incomplete four-way results")
    return trials


def example(tracks, seed=None, policy=None):
    def priority(key):
        group, s, method = key
        row = tracks[key]["meta"]
        other = tracks[group,s,PAIRS[method]]["meta"]
        done = row["complete"] == "1"
        improved = done and method in "CD" and other["complete"] == "0"
        return (improved, done, group=="both", group=="bin", method=="D", method=="C",
                row["strict_complete"]=="1", -s)
    return max((k for k in tracks if seed in (None,k[1]) and policy in (None,k[2])), key=priority)


class Player(pitch.Player):
    @property
    def demo(self):
        return "1234OOABSYNTWFR GLVPHJDIUQX"+"X`"*len(self.tracks)

    @property
    def observation(self):
        available = [s for s in self.data["observations"] if float(s["sim_s"]) <= self.elapsed+1.e-5]
        if self.packet:
            return available[(self.packet-1)%len(available)]
        # Display the primary camera at the most recent sim instant by default.
        return next(s for s in available if s["sim_s"] == available[-1]["sim_s"])

    def latest(self, channel):
        rows = [x for x in self.data[channel] if float(x["sim_s"]) <= self.elapsed+1.e-5]
        return rows[-1] if rows else None

    def key(self, k):
        if k == "O":
            self.compare(PAIRS[self.policy])
        elif k in ("I","U"):
            changes=[]
            for (g,s,m),data in self.tracks.items():
                if m not in "CD":
                    continue
                diff=int(data["meta"]["complete"])-int(self.tracks[g,s,PAIRS[m]]["meta"]["complete"])
                if diff==(1 if k=="I" else -1):
                    changes.append((g,s,m))
            if changes:
                changes.sort()
                index=changes.index(self.track_key)+1 if self.track_key in changes else 0
                self.select(*changes[index%len(changes)])
            else:
                self.note="No paired gain" if k=="I" else "No paired loss"
        elif k in "1234":
            self.compare("ABCD"[int(k)-1])
        elif k == "J":
            self.packet += 1
        elif k in "GLVPH":
            state = dict(G="GRASP", L="LIFT", V="TRANSPORT", P="PLACE", H="RETURN_HOME")[k]
            found = np.flatnonzero(self.data["state"]==state)
            self.paused = True
            if len(found):
                self.elapsed = float(self.data["time"][found[0]])
                self.note = ""
            else:
                self.note = state+" not reached"
        elif k not in "5678M":
            super().key(k)

    def overlay(self):
        base = pitch.Comparison.overlay(self)
        m, x = self.data["meta"], self.observation
        other = self.tracks[self.group,self.seed,PAIRS[self.policy]]["meta"]
        left = [f'10.2   {self.policy}   {NAMES[self.policy]}    {self.group}   #{self.seed}',
                f'{"PAUSED" if self.paused else "PLAYING"}    {self.elapsed:.2f} / {self.duration:.2f} s    {self.data["state"][self.index]}',
                f'Complete {m["complete"]}   Strict {m["strict_complete"]}   Paired {PAIRS[self.policy]}  {other["complete"]}',
                f'End   {m["failure"]} {m["reason"] or m["stop"]}',
                f'Packet {x["packet"]}    {float(x["sim_s"]):.2f}s   {x["source"]}   {x["reason"]}']
        if x.get("conf"):
            left.append(f'YOLO {float(x["conf"]):.3f}   {x["detections"]} at 0.25   {float(x["net_ms"]):.1f} ms')
            rim = self.data["rims"].get(x["packet"])
            if rim:
                left.append(f'Rim sectors   depth {rim["full_sectors"] or "-"}   mask {rim["mask_sectors"] or "-"}   need 31/32')
        if x["detected"] == "1":
            left.append("Proposal mm   "+"  ".join(f'{float(x[k])*1000:.1f}' for k in "xyz"))
        accepted = self.latest("adoptions")
        if accepted:
            left.append("FSM mm   "+"  ".join(f'{float(accepted[k])*1000:.1f}' for k in "xyz"))
        if self.data["choices"]:
            c = self.data["choices"][self.rank]
            left.append(f'T5 #{c["rank"]}    {c["reason"]}   chosen {c["selected"]}')
        if self.debug:
            left.append("GT bin mm   "+"  ".join(f'{float(m["dest_"+k])*1000:.1f}' for k in "xy"))
            audit = self.data["audit_min"]
            if audit:
                left.append(f'GT min at 30 Hz   {float(audit["bin_mm"]):.2f} mm    {audit["link"]}')
        left.append(self.note)
        footer = ("1 FSM   2 T5   3 Whole FSM   4 Whole T5   O pair   A/S seed   B group   Y/N success/failure\n"
                  "Space pause   R restart   G/L/V/P/H stage   T/W/F camera   J packet   Q plan   D scored geometry\n"
                  "C mask   I gain   U loss   Cyan TCP   Gold command   Violet forecast   Green landing   X end")
        return [(None,0,"\n".join(left),""), base[1], (None,2,footer,"")]


class Display(pitch.Display):
    def annotate(self, scene, p):
        super().annotate(scene,p)
        b = p.latest("adoptions")
        if not b:
            return
        kind = self.mj.mjtGeom
        xy = [float(b[k]) for k in "xy"]
        w,h = float(b["ox"])/2, float(b["oy"])/2
        z = float(b["height"])/2
        s,c = np.sin(float(b["yaw"])),np.cos(float(b["yaw"]))
        rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        circle = b["name"]=="round_bin"
        for pad,color in ((0.,[.05,.78,.79,.24]),(.012,[1.,.55,.03,.1])):
            self.mark(scene,kind.mjGEOM_CYLINDER if circle else kind.mjGEOM_BOX,
                      [*xy,z],[w+pad,z,.001] if circle else [w+pad,h+pad,z],color,rot)
        if b["state"]=="VERIFY_FREE_SPACE":
            self.mark(scene,kind.mjGEOM_SPHERE,[*xy,float(b["floor"])+.0183],[.005]*3,[.15,1.,.32,1.])

    def inset(self,rect,ctx,p):
        x = p.observation
        if not p.panel or x["packet"] not in p.data["masks"]:
            return
        mask = p.data["masks"][x["packet"]]
        pixels = np.full((96,128,3), [22,41,61], np.uint8)
        pixels[mask] = [15,190,174]
        box = json.loads(x["box"])
        if box:
            l,t,r,b = np.clip(np.rint(box).astype(int),0,[127,95,127,95])
            pixels[[t,b],l:r+1] = [255,190,64]
            pixels[t:b+1,[l,r]] = [255,190,64]
        from OpenGL import GL
        depth = GL.glIsEnabled(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_DEPTH_TEST)
        try:
            image = pixels[::-1].repeat(2,0).repeat(2,1)
            self.mj.mjr_drawPixels(image.ravel(),None,self.mj.MjrRect(rect.width-268,96,256,192),ctx)
        finally:
            if depth:
                GL.glEnable(GL.GL_DEPTH_TEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--policy",choices=NAMES)
    parser.add_argument("--development",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--assets",type=Path,default=pitch.ASSETS)
    args = parser.parse_args()
    data = bank(args.development)
    chosen = example(data,args.seed,args.policy)
    print("Selected", chosen, len(data), "recordings",flush=True)
    pitch.show(Player(data,*chosen),args.assets,args.check,Display,"Phase 10.2  |  Whole-Mix")
