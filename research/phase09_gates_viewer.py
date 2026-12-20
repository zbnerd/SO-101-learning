"""Ubuntu MuJoCo replay from private-run numeric exports. No integration or control."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import numpy as np
from phase09_pair_viewer import Comparison,Cameras,ASSETS,show,verify,read,key

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-gates-v1"
FIG=ROOT/"figures/phase09/gates"
METHODS=("A","B","Bt","C","D")


def bank():
    tracks={}
    init={}
    for run in ("chain","axes","tilts","ledger","development","reference","final-a","final-b","final-c"):
        if not (DATA/run).is_dir():
            continue
        for old in ([False,True] if run.startswith("final-") else [False]):
            path=DATA if not old else DATA.parent/"phase09-reflex-v1"
            fig=FIG if not old else FIG.parent/"reflex"
            with ZipFile(fig/run/"replay.zip") as archive:
                for row in read(path/run/"trials.csv"):
                    k=key(row)
                    if old and k[2]!="fsm":
                        continue
                    assert init.setdefault(k[1],row["initial"])==row["initial"] and k not in tracks,k
                    with np.load(BytesIO(archive.read(row["track"]+".npz"))) as d:
                        verify(row,d)
                        tracks[k]=dict(d,meta=row)
    return tracks


class Player(Comparison):
    layer=0
    shape=0
    choice=0
    cloud=False
    panel=True

    def __init__(self,*args):
        self.objects=defaultdict(list)
        self.path=defaultdict(list)
        self.options=defaultdict(list)
        self.hit={}
        self.sv={}
        self.reasons={}
        for row in read(DATA/"vision/boxes.csv"):
            self.objects[int(row["seed"]),row["method"]].append(row)
        for row in read(DATA/"chain/poses.csv"):
            self.path[int(row["seed"]),int(row["rank"])].append([float(row[k]) for k in "xyz"])
        for row in read(DATA/"chain/options.csv"):
            self.options[int(row["seed"])].append(row)
        for row in read(DATA/"paths/plans.csv"):
            if row["px"]:
                self.hit.setdefault(int(row["seed"]),row)
        for row in read(DATA/"axes/fit.csv"):
            self.sv.setdefault(int(row["seed"]),row)
        for row in read(DATA/"attribution.csv"):
            self.reasons[int(row["seed"])]=row["flags"]
        super().__init__(*args)

    def select(self,*args):
        super().select(*args)
        self.choice=next((i for i,r in enumerate(self.options[self.seed]) if r["selected"]=="1"),0)

    @property
    def demo(self):
        return "ODDDCUUOQZFMGLVPH ROIN"+"X`"*len(self.tracks)

    def key(self,k):
        if k=="O":
            self.layer=(self.layer+1)%len(METHODS)
        elif k=="D":
            self.shape=(self.shape+1)%4
        elif k=="Q":
            self.choice=(self.choice+1)%max(len(self.options[self.seed]),1)
        elif k=="U":
            self.cloud=not self.cloud
        elif k=="C":
            self.panel=not self.panel
        elif k=="M":
            self.compare("fsm" if "fsm" in self.methods else "H")
        else:
            super().key(k)

    def overlay(self):
        out=super().overlay()
        left=out[0][2].replace("9r-g","9s / 9t")
        left+="\n"+"   ".join(str(i+1)+" "+p for i,p in enumerate(self.methods))
        box=self.objects[self.seed,METHODS[self.layer]]
        left+=f"\nHOME detector {METHODS[self.layer]}   geometry "+("mesh","AABB","OBB","capsule")[self.shape]
        for r in box[:3]:
            left+=f"\n{r['name']} p={float(r['p']):.3f}"
            if r["name"]=="block" and r["x"]:
                error=np.linalg.norm([float(r["x"])-self.data["cube"][0,0],float(r["y"])-self.data["cube"][0,1]])
                left+=f"   xy ({float(r['x']):.3f}, {float(r['y']):.3f})   GT delta {1000*error:.1f} mm"
        if self.reasons.get(self.seed):
            left+="\nOriginal gate "+self.reasons[self.seed][:48]
        if self.options[self.seed]:
            c=self.options[self.seed][self.choice]
            left+="\nT5 preview  "+ " ".join(f"{a['rank']}"+("*" if a["selected"]=="1" else "+" if a["T4"]=="1" else "x") for a in self.options[self.seed])
            left+=f"\n#{c['rank']}   {c['reason']}   cost {c['cost'][:6]}   axis {np.degrees(float(c['yaw'])):.1f} deg"
            if c["roll"]:
                left+=f"   IK roll {np.degrees(float(c['roll'])):.1f} deg"
        if self.seed in self.hit:
            r=self.hit[self.seed]
            left+=f"\nEnvelope  {r['first_link']}   {r['first_s'][:6]} s   {r['margin_mm'][:6]} mm"
        if self.seed in self.sv:
            r=self.sv[self.seed]
            left+=f"\nBaseline IK at {r['index']}   min SV {r['sigma'][:8]}   limit {1000*float(r['limit_rad']):.1f} mrad"
        footer=("Z or number  compare   M baseline   A/S seed   B group   Y/N outcome   Q preflight candidate\n"
                "C HOME RGB-D replay   O detector   D bounds   U cloud   K TCP traces   G/L/V/P/H stages\n"
                "Space pause   R restart   [ ] speed   X end   F/T/I/W view   * selected   + viable   x rejected")
        return [(None,0,left,""),out[1],(None,2,footer,"")]


class Display(Cameras):
    def mark(self,scene,kind,pt,size,rgb,rot=np.eye(3)):
        if scene.ngeom>=scene.maxgeom:
            return
        self.mj.mjv_initGeom(scene.geoms[scene.ngeom],kind,np.array(size,float),np.array(pt,float),
            rot.ravel().copy(),np.array(rgb,np.float32))
        scene.ngeom+=1

    def annotate(self,scene,p):
        super().annotate(scene,p)
        kind=self.mj.mjtGeom
        for i,c in enumerate(p.options[p.seed]):
            color=[.05,.95,.47,.9] if c["selected"]=="1" else [.99,.39,.2,.68]
            self.mark(scene,kind.mjGEOM_SPHERE,json.loads(c["pre"]),[.003]*3,color)
            if i==p.choice:
                for pt in p.path[p.seed,i]:
                    self.mark(scene,kind.mjGEOM_SPHERE,pt,[.0017]*3,[.74,.38,1.,.88])
        if p.seed in p.hit:
            self.mark(scene,kind.mjGEOM_SPHERE,[p.hit[p.seed]["p"+k] for k in "xyz"],[.007]*3,[1,.1,.1,.95])
        if p.shape:
            for g in np.where(self.m.geom_contype+self.m.geom_conaffinity>0)[0]:
                if self.m.geom_bodyid[g]==0 or np.linalg.norm(self.d.geom_xpos[g])>1.:
                    continue
                rot=self.d.geom_xmat[g].reshape(3,3)
                pos=self.d.geom_xpos[g]+rot@self.m.geom_aabb[g,:3]
                size=self.m.geom_aabb[g,3:].copy()
                shape=kind.mjGEOM_BOX
                if p.shape==1:
                    size,rot=abs(rot)@size,np.eye(3)
                if p.shape==3:
                    shape=kind.mjGEOM_CAPSULE
                    order=np.roll(np.arange(3),2-size.argmax())
                    rot=rot[:,order]
                    size=[np.linalg.norm(size[order[:2]]),size.max(),0]
                self.mark(scene,shape,pos,size,[.3,.88,.72,.19],rot)
        if p.cloud and getattr(self,"rendered",None)==p.seed:
            for pt in self.points:
                self.mark(scene,kind.mjGEOM_SPHERE,pt,[.0016]*3,[.22,.74,.99,.8])

    def inset(self,rect,ctx,p):
        if not (p.panel or p.cloud):
            return
        mj=self.mj
        w,h=256,192
        if getattr(self,"rendered",None)!=p.seed:
            self.frame(p.data,0)
            cam=mj.MjvCamera()
            cam.type=mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid=self.m.camera("top").id
            scene=mj.MjvScene(self.m,maxgeom=1200)
            mj.mjv_updateScene(self.m,self.d,mj.MjvOption(),None,cam,mj.mjtCatBit.mjCAT_ALL,scene)
            rgb=np.empty((h,w,3),np.uint8)
            buf=np.empty((h,w),np.float32)
            box=mj.MjrRect(0,0,w,h)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,ctx)
            try:
                mj.mjr_render(box,scene,ctx)
                mj.mjr_readPixels(rgb,buf,box,ctx)
            finally:
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW,ctx)
            self.rgb=rgb[::-1].copy()
            near=self.m.vis.map.znear*self.m.stat.extent
            far=self.m.vis.map.zfar*self.m.stat.extent
            z=near/(1-buf[::-1]*(1-near/far))
            u=np.clip((.96-z)*2,0,1)
            self.depth=(np.stack((u**2,u**.5,1-u),2)*255).astype(np.uint8)
            y,x=np.indices(z.shape)
            f=h/(2*np.tan(np.deg2rad(self.m.cam_fovy[cam.fixedcamid]/2)))
            xyz=np.stack(((x+.5-w/2)*z/f,(h/2-y-.5)*z/f,-z),2)
            points=xyz@self.d.cam_xmat[cam.fixedcamid].reshape(3,3).T+self.d.cam_xpos[cam.fixedcamid]
            self.points=points[(points[:,:,2]>.002)&(z<1)][::10][:600]
            self.rendered=p.seed
            self.masks={}
            with ZipFile(FIG/"masks.zip") as bundle:
                name=str(p.seed)+".npz"
                if name in bundle.namelist():
                    with np.load(BytesIO(bundle.read(name))) as z:
                        self.masks=dict(z)
            self.frame(p.data,p.index)
        if not p.panel or rect.width<1050 or rect.height<690:
            return
        rgb=self.rgb.copy()
        k=METHODS[p.layer]
        for i,mask in enumerate(self.masks.get(k,())):
            rgb[mask]=.6*rgb[mask]+np.roll([20,98,75],i)
        for r in p.objects[p.seed,k]:
            x,y,u,v=[max(0,int(float(r[j]))) for j in ("left","top","right","bottom")]
            rgb[y:v,x:x+1]=rgb[y:v,u:u+1]=rgb[y:y+1,x:u]=rgb[v:v+1,x:u]=[255,209,40]
        # Draw both panels above the replay geometry. The table otherwise
        # occludes part of the RGB raster at the default free-camera angle.
        from OpenGL import GL
        depth_test=GL.glIsEnabled(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_DEPTH_TEST)
        try:
            for i,im in enumerate([rgb,self.depth]):
                mj.mjr_drawPixels(im[::-1].copy().ravel(),None,mj.MjrRect(rect.width-w-10,68+i*(h+4),w,h),ctx)
        finally:
            if depth_test:
                GL.glEnable(GL.GL_DEPTH_TEST)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=3802005)
    cli.add_argument("--policy",default="T5")
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=bank()
    group=next(g for g,s,k in data if (s,k)==(args.seed,args.policy))
    show(Player(data,group,args.seed,args.policy),ASSETS,args.check,Display,"9s / 9t  |  preflight")
