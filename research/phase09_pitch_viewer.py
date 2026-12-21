"""9v/w. Paused replay from Kaggle. Optional private 9u packet mount, never a robot driver."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from phase09_pair_viewer import Comparison,Cameras,ASSETS,show,verify,read,key
from phase09_gates_viewer import Display as Marks
from phase09_pitch_math import angle

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-pitch-v1"
FIG=ROOT/"figures/phase09/pitch"
NAMES=dict(A="9s H",B="Fixed",C="Auto",D="Auto + carry IK",E="Auto + T5",
           F="Staged",G="Views",H="Views + auto",P="Entry only",L="Lift only")


FUSION=ROOT/"results/phase09-fusion-v1"
XFIG=ROOT/"figures/phase09/fusion"
NEW=NAMES|dict(I="Views + auto + T5",J="I + shape",K="J + recheck",L="K + hierarchy")


def bank(fusion=False):
    tracks={}
    detections=defaultdict(list)
    audit=FUSION/"x-audit" if fusion else DATA/"review"
    distances={r["track"]:r for r in read(audit/"audit.csv")} if (audit/"audit.csv").exists() else {}
    table=audit/"detections.csv"
    if table.exists():
        for item in read(table):
            if item["matched"]=="1":
                detections[item["track"]].append(item)
    groups=[(DATA/"development",FIG),*((d,XFIG) for d in sorted(FUSION.glob("*")))] if fusion else [
        (d,FIG) for d in sorted(DATA.glob("*"))]
    for folder,root in groups:
        if not (folder/"trials.csv").is_file():
            continue
        metadata={}
        for name in ("choices","poses","angles","views","stages"):
            values=defaultdict(list)
            if (folder/(name+".csv")).exists():
                for row in read(folder/(name+".csv")):
                    values[row["track"]].append(row)
            metadata[name]=values
        with ZipFile(root/folder.name/"replay.zip") as archive:
            for row in read(folder/"trials.csv"):
                if fusion and root==FIG and (row["policy"] not in "ACEGH" or row["split"]!="validation"):
                    continue
                k=key(row)
                assert k not in tracks
                name=row["track"]
                with np.load(BytesIO(archive.read(name+".npz"))) as d:
                    verify(row,d)
                    tracks[k]=dict(d,meta=row,job=folder.name,matches=detections[name],audit_min=distances.get(name),
                                   **{m:v[name] for m,v in metadata.items()})
    return tracks


def example(tracks):
    def quality(k):
        g,s,m=k
        a=tracks.get((g,s,"A"),{}).get("meta",{})
        r=tracks[k]["meta"]
        win=r["complete"]=="1"
        gained=win and a.get("complete")=="0"
        i=tracks.get((g,s,"I"),{}).get("meta",{})
        return (win and m=="J" and i.get("complete")=="0" and r["split"]=="test",
                win and m=="J" and i.get("complete")=="0",
                gained and m in "IJKL" and g=="both",gained and m in "IJKL",gained and m=="H" and a.get("select_ok")=="0" and g=="both",
                gained and m=="H" and a.get("select_ok")=="0",gained and g=="both",
                gained and m=="C",gained,win and m=="C",win)
    return max(tracks,key=quality)


class Player(Comparison):
    cloud=False
    panel=True
    debug=False
    rank=0
    root=None
    fusion=False

    def select(self,*args):
        super().select(*args)
        self.rank=next((n for n,x in enumerate(self.data["choices"]) if x["selected"]=="1"),0)
        extents=[x for x in self.data["stages"] if x["stage"]=="extent"]
        self.extent=next((x for x in extents if x["forecast"]=="0"),extents[0] if extents else None)
        self.camera_note=""
        self.packet=0

    @property
    def demo(self):
        return "1234567890-,QUD;DCCOTIWFGLVPHX"+"X`"*len(self.tracks)

    def key(self,k):
        if self.fusion and k in ("9","0","-",","):
            self.compare({"9":"I","0":"J","-":"K",",":"L"}[k])
        elif k=="J":
            self.packet+=1
        elif k=="C":
            self.panel=not self.panel
        elif k=="U":
            self.cloud=not self.cloud
        elif k=="D":
            self.debug=not self.debug
        elif k==";" and self.debug and self.data["audit_min"]:
            self.elapsed=float(self.data["audit_min"]["at_s"])
            self.paused=True
        elif k=="Q":
            self.rank=(self.rank+1)%max(1,len(self.data["choices"]))
        elif k=="M":
            self.compare("A")
        elif k=="O":
            self.compare({"A":"G","C":"H","G":"A","H":"C"}.get(self.policy,"G"))
        elif k=="E":
            i=np.flatnonzero(self.data["state"]=="APPROACH")
            self.paused=True
            self.elapsed=self.data["time"][i[0]] if len(i) else 0.
        elif k in "12345678" and k:
            self.compare(chr(64+int(k)))
        else:
            super().key(k)

    def overlay(self):
        out=super().overlay()
        m=self.data["meta"]
        f=self.index
        q=self.data["q"][f]
        near=self.data["angles"]
        selected=[x for x in near if x["chosen"]=="1" and x["forecast"]=="0"]
        left=out[0][2].replace("9r-g","9v/w")
        if self.fusion:
            left=left.replace("9v/w","9x")
        left+="\n"+(NEW if self.fusion else NAMES)[self.policy]+"  "+m["split"]+"    "+self.camera_note
        left+=f'\nTop {m["top"]}   target gate {m["select_ok"]}    looks {m["look_count"]}    {m["reason"]}'
        left+=f'\nTCP pitch {np.degrees(angle(q)):.2f} deg    wrist roll {np.degrees(q[4]):.1f} deg'
        for x in selected:
            left+=f'\n{x["stage"]} +{float(x["delta"]):.4f} rad   {x["profile"]}   margin {float(x["path_limit"]):.3f} rad'
        if self.data["choices"]:
            x=self.data["choices"][self.rank]
            left+=f'\nT5 #{x["rank"]}   {x["reason"]}   selected {x["selected"]}'
            if x.get("margin_mm"):
                left+=f'    predicted margin {float(x["margin_mm"]):.2f} mm'
        if self.extent:
            a=self.extent
            left+=f'\nBin XY half (mm)  old {float(a["old_x"])*1000:.1f}  new {float(a["new_x"])*1000:.1f} x {float(a["new_y"])*1000:.1f}  sigma {float(a["sigma"])*1000:.1f}'
            left+="  preview" if a["forecast"]=="1" else "  transfer"
        rejected=[a for a in self.data["stages"] if a.get("result") not in (None,"","clear","raised","confirmed")]
        if rejected:
            left+=f'\nLast check   {rejected[-1]["stage"]}   {rejected[-1]["result"]}'
        if self.debug:
            left+="\nGT xyz m   "+" ".join(f"{x:.4f}" for x in self.data["cube"][f,:3])
            a=self.data["audit_min"]
            if a:
                left+=f'\n[;] nearest bin at {float(a["at_s"]):.2f}s    {a["link"]}    {float(a["bin_mm"]):.2f} mm (30 Hz)'
        return [(None,0,left,""),out[1],(None,2,
            ("9 I   0 J   - K   , L     amber old / cyan new   purple GT (D)\n" if self.fusion else "")+
            "1-8 A-H   M baseline   O perception   Z next   A/S seed   B group   Y/N outcome\n"
            "E/G/L/V/P/H stage   Q proposal   C images  J packet  U points   D GT   F/T/I/W view\n"
            "Space pause   [ ] speed   R reset   X end   K TCP target (gold) / actual (cyan)","")]


class Display(Cameras):
    mark=Marks.mark

    def annotate(self,scene,p):
        super().annotate(scene,p)
        kind=self.mj.mjtGeom
        pads=self.d.geom_xpos[[self.m.geom(k).id for k in ("left_pad","right_pad")]]
        tcp=pads.mean(0)
        for t in np.linspace(0,.045,12):
            self.mark(scene,kind.mjGEOM_SPHERE,tcp+t*self.d.body("gripper").xmat.reshape(3,3)[:,2],
                      [.0019]*3,[.25,.95,.55,.95])
        rank=int(p.data["choices"][p.rank]["rank"]) if p.data["choices"] else None
        for x in p.data["poses"]:
            if int(x["rank"])==rank:
                self.mark(scene,kind.mjGEOM_SPHERE,[float(x[k]) for k in "xyz"],[.0016]*3,[.7,.32,.95,.85])
        seen=[x for x in p.data["views"] if x.get("x") and x.get("y") and float(x["sim_s"])<=p.elapsed+1.e-5]
        if seen:
            view=seen[-1]
            xy=[float(view[k]) for k in "xy"]
            self.mark(scene,kind.mjGEOM_CYLINDER,[*xy,.054],[max(.001,float(view["uncertainty_mm"] or 0)/1000),.003,.001],[.94,.67,.06,.96])
        if p.extent:
            a=p.extent
            xy=np.array([float(a[k]) for k in ("bin_x","bin_y")])
            for label,color in (("old",[1,.56,.11,.13]),("new",[.12,.84,.88,.20])):
                wh=[float(a[label+"_"+k]) for k in "xy"]
                self.mark(scene,kind.mjGEOM_BOX,[*xy,.025],[*wh,.025],color)
            self.mark(scene,kind.mjGEOM_CYLINDER,[*xy,.055],[float(a["sigma"]),.002,.001],[.92,.42,.05,.9])
        if p.debug:
            meta=p.data["meta"]
            r=.105 if meta["shape"]=="round_bin" else None
            theta=float(meta["dest_yaw"])
            c,s=np.cos(theta),np.sin(theta)
            rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            self.mark(scene,kind.mjGEOM_CYLINDER if r else kind.mjGEOM_BOX,
                      [float(meta["dest_x"]),float(meta["dest_y"]),.025],
                      [r,.025,.001] if r else [.104,.091,.025],[.76,.32,.97,.2],rot)
        if getattr(self,"shown",None)==p.track_key:
            for obj in self.predicted:
                self.mark(scene,kind.mjGEOM_SPHERE,obj["position"],[.004]*3,[.95,.7,.05,1.])
                half=np.asarray(obj["dimensions"])*.5
                self.mark(scene,kind.mjGEOM_BOX,obj["position"],half,[.98,.6,.05,.19])
                self.mark(scene,kind.mjGEOM_BOX,obj["position"],half+[.012,.012,.008],[.9,.25,.05,.1])
            if p.cloud:
                for pt in self.points:
                    self.mark(scene,kind.mjGEOM_SPHERE,pt,[.0016]*3,[.22,.74,.99,.8])

    def reconstruct(self,p,ctx):
        # Geometry replay only. No claim of identical pixels or recovery of hidden sensor inputs.
        mj=self.mj
        w,h=256,192
        self.frame(p.data,0)
        camera=mj.MjvCamera()
        camera.type=mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid=self.m.camera("top").id
        scene=mj.MjvScene(self.m,maxgeom=1200)
        mj.mjv_updateScene(self.m,self.d,mj.MjvOption(),None,camera,mj.mjtCatBit.mjCAT_ALL,scene)
        rgb=np.empty((h,w,3),np.uint8)
        buf=np.empty((h,w),np.float32)
        rect=mj.MjrRect(0,0,w,h)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,ctx)
        try:
            mj.mjr_render(rect,scene,ctx)
            mj.mjr_readPixels(rgb,buf,rect,ctx)
        finally:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW,ctx)
        near=self.m.vis.map.znear*self.m.stat.extent
        far=self.m.vis.map.zfar*self.m.stat.extent
        z=near/(1-buf[::-1]*(1-near/far))
        val=np.clip((.96-z)*2,0,1)
        self.images=[rgb[::-1].copy(),(255*np.stack((val**2,np.sqrt(val),1-val),2)).astype(np.uint8)]
        y,x=np.indices(z.shape)
        f=h/(2*np.tan(np.deg2rad(self.m.cam_fovy[camera.fixedcamid]/2)))
        rays=np.stack(((x+.5-w/2)*z/f,(h/2-y-.5)*z/f,-z),2)
        xyz=rays@self.d.cam_xmat[camera.fixedcamid].reshape(3,3).T+self.d.cam_xpos[camera.fixedcamid]
        self.points=xyz[(xyz[:,:,2]>.002)&(z<1)][::10][:600]
        p.camera_note="Re-rendered initial pose"
        self.frame(p.data,p.index)
        # Overlap matching used truth masks after execution. Keep those scores in debug mode only.
        items=p.data["matches"] if p.debug else []
        if items:
            item=items[p.packet%len(items)]
            self.predicted=[dict(position=np.array([float(item[k]) for k in "xyz"]),
                                 dimensions=[float(item["d"+k]) for k in "xyz"])]
            p.camera_note+=f' | audit #{item["id"]} {item["name"]} {float(item["confidence"]):.2f} at {int(item["tick"])/600:.2f}s'

    def prepare(self,p,ctx):
        self.shown=p.track_key
        self.mode=(p.packet,p.debug)
        self.predicted=[]
        self.points=[]
        self.images=[]
        p.camera_note="Reduced replay"
        if not p.root:
            return self.reconstruct(p,ctx)
        path=p.root/(p.data["job"]+"-"+str(p.seed)+"-"+p.policy)
        if not (path/"index.json").exists():
            return self.reconstruct(p,ctx)
        from phase09_expert_pack import unpack
        data=dict(unpack(path))
        records=[json.loads(x) for x in data["sensor.jsonl"].splitlines()]
        ids=[x["data"]["index"] for x in records if x["kind"]=="camera"]
        if not ids:
            return self.reconstruct(p,ctx)
        indexed={x["data"]["camera"]:x["data"] for x in records if x["kind"]=="observation"}
        first=ids.index(next(iter(indexed))) if indexed else 0
        i=ids[(first+p.packet)%len(ids)]
        obs=indexed.get(i)
        d=data.get(f"sensor/depth{i}.npz")
        if d is None:
            return
        rgb=data.get(f"sensor/native{i}.npz",{}).get("top")
        z=d["top"]
        h,w=z.shape
        c=d["top_cal"]
        f=h/(2*np.tan(np.deg2rad(c[-1]/2)))
        y,x=np.indices((h,w))
        points=np.stack(((x+.5-w/2)*z/f,(h/2-y-.5)*z/f,-z),2)@c[3:12].reshape(3,3).T+c[:3]
        fg=d["top_ref"]-z>.002
        self.points=points[fg][::5][:700]
        col=np.clip((.96-z)*2,0,1)
        depth=(255*np.stack((col**2,np.sqrt(col),1-col),2)).astype(np.uint8)
        unknown=fg.copy()
        if obs:
            self.predicted=obs["prediction"]
            for j,a in enumerate(self.predicted):
                m=data[obs["source"]]["mask"+str(j)]
                unknown&=~m
                depth[m]=.4*depth[m]+np.roll([12,106,19],j)
                l,t,u,v=map(int,a["bbox"])
                depth[t:v,l:l+1]=depth[t:v,u:u+1]=depth[t:t+1,l:u]=depth[v:v+1,l:u]=[255,212,32]
        depth[unknown]=[250,55,35]
        if p.debug:
            truth=data[f"truth/seg{i}.npz"]["block"]
            depth[truth]=[198,110,245]
        self.images=[depth] if rgb is None else [rgb,depth]
        p.camera_note="Packet "+str(i)+"   "+" ".join(f'{x["class_name"]} #{x["object_id"]} {x["confidence"]:.2f}' for x in self.predicted)

    def inset(self,rect,ctx,p):
        if getattr(self,"shown",None)!=p.track_key or self.mode!=(p.packet,p.debug):
            self.prepare(p,ctx)
        if not p.panel:
            return
        from OpenGL import GL
        depth=GL.glIsEnabled(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_DEPTH_TEST)
        try:
            for i,image in enumerate(self.images):
                h,w=image.shape[:2]
                self.mj.mjr_drawPixels(image[::-1].copy().ravel(),None,self.mj.MjrRect(rect.width-w-12,80+i*(h+4),w,h),ctx)
        finally:
            if depth:
                GL.glEnable(GL.GL_DEPTH_TEST)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--seed",type=int)
    cli.add_argument("--policy")
    cli.add_argument("--blocks",type=Path)
    cli.add_argument("--fusion",action="store_true",help="9x, isolate the former lift-only label L")
    args=cli.parse_args()
    tracks=bank(args.fusion)
    match=example({k:v for k,v in tracks.items() if (args.seed is None or k[1]==args.seed)
                   and (not args.policy or k[2]==args.policy)})
    print("paused",match,flush=True)
    player=Player(tracks,*match)
    player.fusion=args.fusion
    player.root=args.blocks
    show(player,ASSETS,args.check,Display,"9x  |  fusion" if args.fusion else "9v + 9w  |  adaptive pitch")
