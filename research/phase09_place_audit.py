"""Live recorder, simulated tactile channels and isolated post-hoc outcome labels."""
import numpy as np
from itertools import product
from phase09_lift import old,ctl,arm,audit
from phase09_carry_check import labels,category

CORNERS=np.array(list(product([-.014,.014],repeat=3)))


class Tape:
    """Read-only observation before each 30 Hz action, applied subcommands and scoring poses."""
    def __init__(self,t):
        self.t,self.api=t,t.mj
        self.stage="prefix"
        self.steps=0
        self.frames=[]
        self.actions=[]
        self.qpos=[]
        self.qvel=[]

    def __getattr__(self,key):
        return getattr(self.api,key)

    def mj_step(self,m,d):
        t=self.t
        if d is t.d:
            self.actions.append(d.ctrl[t.ua].copy())
            if self.steps%20==0:
                self.qpos.append(d.qpos.copy())
                self.qvel.append(d.qvel[t.va].copy())
                pos=d.body("block").xpos
                tcp=t.tcp()
                L,R=d.geom_xpos[t.pads]
                quat=d.body("gripper").xquat
                self.frames.append(dict(frame=len(self.frames),time=d.time,stage=self.stage,
                    x=tcp[0],y=tcp[1],z=tcp[2],cx=pos[0],cy=pos[1],cz=pos[2],
                    lx=L[0],ly=L[1],lz=L[2],rx=R[0],ry=R[1],rz=R[2],
                    jaw=d.qpos[t.qa[5]],**dict(zip(("qw","qx","qy","qz"),quat))))
            self.steps+=1
        self.api.mj_step(m,d)
        if d is t.d and self.steps%20==1:
            f,_,_=old.sensed(t,True)
            self.frames[-1].update(left=f[0],right=f[1])

    def prefix(self,row):
        k=row.get("pre_frames",0)
        for i,f in enumerate(self.frames):
            j=i-k
            f["stage"]=("approach" if j<0 else "align" if j<40 else "descend" if j<88
                        else "close" if j<138 else "lift" if j<198 else "hold")


class Sensors:
    """Simulated bin-base load cell and wall contact strip. Neither identifies the other body."""
    def __init__(self,t):
        m=t.m
        self.floor={m.geom(n).id for n in ("bin_floor","bin_0")}
        self.walls={i for i,b in enumerate(m.geom_bodyid) if m.body(b).name in
                    ("round_bin","square_bin") and i not in self.floor}

    def read(self,t):
        f,alarm,_=old.sensed(t,True)
        load=0.
        wrench=np.empty(6)
        for i,(a,b) in enumerate(t.d.contact.geom):
            if a in self.walls or b in self.walls:
                alarm=True
            if a in self.floor or b in self.floor:
                t.mj.mj_contactForce(t.m,t.d,i,wrench)
                load+=max(0,wrench[0])
        return f,alarm,load


def relative_extents(pos,rotation,center,axes):
    return (pos+CORNERS@rotation.T-center)@axes


class Judge:
    """Ground truth. None of the fields of this class grant or stop motion."""
    def __init__(self,t,kind):
        self.kind=kind
        self.ids=labels(t)
        self.floor={t.m.geom(n).id for n in ("bin_0","bin_floor")}
        self.hit=set()
        self.origin=audit.relative(t.d)
        self.records=[]
        self.m=t.m
        self.cube=t.m.body("block").id
        self.idx=t.m.jnt_dofadr[t.m.joint("block_free").id]
        self.first_release=None
        self.lost=self.drop=self.bounced=self.early=False
        self.high=t.d.body("block").xpos[2]
        self.maxima={}
        self.supported=False

    def sample(self,t,stage,f,load,final):
        m,d=t.m,t.d
        obj=d.body("block")
        support=False
        touched=set()
        for a,b in d.contact.geom:
            label=category(self.ids[a],self.ids[b])
            if {self.ids[a],self.ids[b]}=={"pad","payload"}:
                touched.add(a if self.ids[a]=="pad" else b)
            if label=="payload_bin" and (a in self.floor or b in self.floor) and stage!="transfer":
                support=True
            elif label:
                self.hit.add(label)
        if stage in ("transfer","lower") and len(touched)!=2:
            self.lost=True
        if stage=="transfer":
            self.high=max(self.high,obj.xpos[2])
            self.drop|=self.high-obj.xpos[2]>.005 and not touched
        if stage=="open" and self.first_release is None:
            self.first_release=(obj.xpos.copy(),obj.xmat.copy())
            self.early=not support
        if stage in ("open","withdraw","settle"):
            self.bounced|=self.supported and not support and obj.xpos[2]>.020
            self.supported|=support
        self.maxima["peak_pad_n"]=max(self.maxima.get("peak_pad_n",0.),*f)
        self.maxima["peak_floor_n"]=max(self.maxima.get("peak_floor_n",0.),load)
        if stage=="transfer":
            rel,R,_=audit.relative(d)
            a=d.qacc[self.idx:self.idx+3]
            force=a[:2]*m.body_mass[self.cube]
            moment=np.cross(obj.xpos-t.tcp(),np.r_[force,0])
            vals=dict(axy=np.linalg.norm(a[:2]),az=abs(a[2]),angular=np.linalg.norm(d.qacc[self.idx+3:self.idx+6]),
                      inertia_n=np.linalg.norm(force),moment_nm=np.linalg.norm(moment),
                      slip_mm=1000*np.linalg.norm(rel-self.origin[0]),carry_turn_deg=audit.angle(R,self.origin[1]),
                      joint_v=max(abs(d.qvel[t.va[:5]])),joint_a=max(abs(d.qacc[t.va[:5]])))
            for k,x in vals.items():
                self.maxima[k]=max(x,self.maxima.get(k,0))
            if final:
                reading=audit.label(t,(0.,np.zeros(3),self.origin))
                t.mj.frames[-1].update(vals,left_t=reading["left_t"],right_t=reading["right_t"])
        if final:
            t.mj.frames[-1]["load"]=load
            self.records.append(dict(support=support,pads=len(touched),stage=stage,
                                     xyz=obj.xpos.copy(),speed=np.linalg.norm(d.qvel[self.idx:self.idx+3]),
                                     omega=np.linalg.norm(d.qvel[self.idx+3:self.idx+6]),rot=obj.xmat.copy()))

    def score(self,t,rec):
        dest=t.d.body(self.kind)
        center=dest.xpos
        axes=dest.xmat.reshape(3,3)
        result=dict(**self.maxima,hit_types="+".join(sorted(self.hit)),unexpected=int(bool(self.hit)),
                    lost=int(self.lost),drop=int(self.drop),bounce=int(self.bounced),
                    unsupported_open=int(self.early))
        stable=[]
        legacy=[]
        for x in self.records:
            if x["stage"]!="settle":
                continue
            pts=relative_extents(x["xyz"],x["rot"].reshape(3,3),center,axes)
            xy=pts[:,:2]
            radial=self.kind=="round_bin"
            fits=(np.linalg.norm(xy,axis=1).max()<=.100 if radial else (abs(xy)<=[.100,.087]).all())
            old_fits=(np.linalg.norm(xy,axis=1).max()<=.101 if radial else (abs(xy)<=[.101,.088]).all())
            whole=fits and pts[:,2].min()>=.003 and pts[:,2].max()<=.048
            legacy.append(old_fits and .003<x["xyz"][2]<.048 and not x["pads"] and x["speed"]<.04)
            stable.append(whole and x["support"] and not x["pads"] and x["speed"]<.005 and x["omega"]<.1)
        for n,s in [(15,legacy),(30,stable),(60,stable)]:
            result[f"stable{n}"]=int(len(s)>=n and all(s[-n:]))
        obj=t.d.body("block")
        if self.first_release:
            pos,rot=self.first_release
            result.update(release_mm=1000*np.linalg.norm(obj.xpos[:2]-pos[:2]),
                          rotation_deg=audit.angle(obj.xmat,rot),
                          placement_mm=1000*np.linalg.norm(obj.xpos[:2]-center[:2]))
        result["seated"]=int(rec["withdraw"] and result["stable60"] and not self.bounced)
        result["physical"]=int(result["seated"] and not any((self.drop,self.lost,self.hit,self.early))
                               and not rec["wrong"] and rec["lift"] and rec["hold"] and not rec["collision"])
        result["strict"]=int(result["physical"] and rec["qualified"] and rec["post_correct"] and rec["correct"]
                             and rec["plan_planned"] and result["slip_mm"]<=2 and result["carry_turn_deg"]<=5)
        rec.update(result)
