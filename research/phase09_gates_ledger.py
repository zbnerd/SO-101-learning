"""Kaggle-private recording pilot. Capture the production callbacks, export after termination."""
from contextlib import contextmanager
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import random
import numpy as np
import torch
from phase09_expert_storage import space,bench
from phase09_expert import Episode, verify, summary, wire, filehash, unique_split
from phase09_gates_probe import h, parallel, rig, layout, policy, watch, cam
from phase09_pair_roll import Classical, Record, measure, pack

ROOT=h.OUT/"expert"
CONFIG=json.loads(Path("records.json").read_text())


def episode(job,seed,scene,split,label):
    return Episode(ROOT,dict(id=f"{job}-{seed}-{label}",experiment=job,seed=seed,scene=scene,
        placement=scene,lineage=scene,split=split,controller=label,commit=CONFIG["commit"],
        source=CONFIG["source"],environment=CONFIG["environment"],weight=policy.DEPTH_SHA))


def first(v):
    hits=np.flatnonzero(v)
    return int(hits[0]) if len(hits) else None


def digest(a):
    return sha256(np.asarray(a).tobytes()).hexdigest()


def rng():
    state=np.random.get_state()
    return digest(state[1]),state[2:],random.getstate(),digest(torch.get_rng_state().numpy())


class Capture(Record):
    def __init__(self,t,a,db):
        super().__init__(t,a)
        self.db=db
        self.phys=defaultdict(list)
        self.contacts=[]
        self.packets=[]
        self.detections=[]
        self.truth=[]
        self.segments=[]
        self.frames_rgb=[]
        self.match=[]
        self.tic=perf_counter()

    def mj_step(self,m,d):
        before=self.steps
        try:
            return super().mj_step(m,d)
        finally:
            if d is self.t.d and self.steps>before:
                t=self.t
                for k,v in (("time",d.time),("wall",perf_counter()-self.tic),("q",d.qpos[t.qa]),
                            ("v",d.qvel[t.va]),("a",d.qacc[t.va]),("pad",np.array(self.last_force)),
                            ("load",self.load),("veto",self.manager.s.latched or "")):
                    self.phys[k].append(v)
                self.truth.append(d.joint("block_free").qpos.copy())
                for c in d.contact:
                    self.contacts.append([before,int(c.geom1),int(c.geom2),*c.pos,*c.frame[:3],c.dist])

    @contextmanager
    def observe(self):
        t,a=self.t,self.manager
        original,sample,approve=t.snapshot,watch.sample,a.authorize
        def snap(r,s,i,*args,**kwargs):
            tick=perf_counter()
            data,refs=original(r,s,i,*args,**kwargs)
            self.packets.append((self.steps,i,(perf_counter()-tick)*1000,t.d.qpos.copy(),
                    {k:(z.copy(),refs[k].copy(),np.r_[c.origin,c.rotation.ravel(),c.fovy]) for k,(z,c) in data.items()}))
            return data,refs
        def detect(*args,**kwargs):
            render=self.manager.r.render
            def copy_rgb(*a,**kw):
                frame=render(*a,**kw)
                if frame.ndim==3:
                    self.frames_rgb.append((len(self.packets)-1,frame.copy()))
                return frame
            with patch.object(self.manager.r,"render",copy_rgb):
                return record(*args,**kwargs)
        def record(*args,**kwargs):
            out=sample(*args,**kwargs)
            obs,unassigned,_,_,ms=out
            self.detections.append((len(self.packets)-1,unassigned,ms,
                [({k:v for k,v in vars(o.item).items() if k not in ("mask","inside")},o.item.mask.copy()) for o in obs]))
            return out
        def authorize(u,linear=True):
            status="approved"
            try:
                return approve(u,linear)
            except Exception as exc:
                status=str(exc)
                raise
            finally:
                self.segments.append((self.steps,a.c.state,linear,np.array(u),status))
        with patch.object(t,"snapshot",snap),patch.object(watch,"sample",detect),patch.object(a,"authorize",authorize):
            yield

    def export(self,row,ev,*,native_only=False):
        t,db,mj=self.t,self.db,self.api
        task=db.event("task",goal="Place the designated block inside the bin and return HOME",source="simulated")
        for change in ev:
            db.event("recovery" if change["state"]=="RECOVERY" else "subtask",task,**change)
        for i,(idx,state,linear,cmd,status) in enumerate(self.segments):
            name=db.arrays("plans",f"segment{i}",commands=cmd)
            db.event("segment",task,index=idx,state=state,linear=linear,path=name,status=status)
        n=self.steps
        physical={k:np.array(v) for k,v in self.phys.items()}
        physical["ctrl"]=np.asarray(self.actions).reshape(n,6)
        source=db.arrays("sensor","physics",**physical)
        db.arrays("truth","replay",qpos=[*self.qpos,t.d.qpos.copy()],geom_body=t.m.geom_bodyid,geom_size=t.m.geom_size,cam_pos=t.m.cam_pos,cam_quat=t.m.cam_quat)
        db.event("physics",task,"sensor",rows=n,source=source,hz=600,origin="after integration")
        db.arrays("truth","contact",samples=np.array(self.contacts).reshape(-1,10),cube=np.asarray(self.truth).reshape(n,7))
        d=mj.MjData(t.m)
        for i,(step,frame,ms,q,sensors) in enumerate(self.packets):
            entries={}
            for k,(z,ref,cal) in sensors.items():
                entries[k]=z
                entries[k+"_ref"]=ref
                entries[k+"_cal"]=cal
            src=db.arrays("sensor",f"depth{i}",**entries)
            db.event("camera",task,"sensor",index=i,step=step,frame=frame,latency_ms=ms,source=src,valid=True)
            # Isolated label render after the final action, never in a control callback.
            d.qpos[:]=q
            mj.mj_forward(t.m,d)
            if native_only:
                # Restore auxiliary-camera extrinsics on this audit copy, never on the plant.
                cal=sensors["top"][2]
                d.cam_xpos[t.top]=cal[:3]
                d.cam_xmat[t.top]=cal[3:12]
            r=self.manager.r
            for num,original in self.frames_rgb:
                if i==num:
                    r.update_scene(d,camera="top",scene_option=t.opts)
                    replay=r.render()
                    self.match.append(int(np.array_equal(original,replay)))
                    db.arrays("sensor",f"native{i}",top=original)
            r.enable_segmentation_rendering()
            try:
                r.update_scene(d,camera="top",scene_option=t.opts)
                mask=r.render()
                ids=np.where(mask[...,1]==mj.mjtObj.mjOBJ_GEOM,mask[...,0],-1)
            finally:
                r.disable_segmentation_rendering()
            gt={"geom":ids}
            for obj in ("block",row["shape"]):
                gt[obj]=np.isin(ids,t.geoms[obj])
                gt[obj+"_pose"]=np.r_[d.body(obj).xpos,d.body(obj).xquat]
            db.arrays("truth",f"seg{i}",**gt)
        for k,unassigned,ms,obs in self.detections:
            src=db.arrays("sensor",f"masks{k}",**{f"mask{i}":mask for i,(_,mask) in enumerate(obs)})
            db.event("observation",task,"sensor",camera=k,unclassified=unassigned,latency_ms=ms,
                     prediction=[obj for obj,_ in obs],source=src)
        states=[*self.qpos,t.d.qpos.copy()]
        sensors=defaultdict(list)
        with mj.Renderer(t.m,height=96,width=128) as camera:
            # Reprojection from saved states, distinct from policy packets.
            for i,q in enumerate(states):
                d.qpos[:]=q
                mj.mj_forward(t.m,d)
                tcp=d.geom_xpos[t.pads].mean(0)
                rot=d.body("gripper").xmat.copy()
                jac=np.zeros((6,t.m.nv))
                mj.mj_jac(t.m,d,jac[:3],jac[3:],tcp,t.m.body("gripper").id)
                sv=np.linalg.svd(jac[:,t.va[:5]],compute_uv=False)
                for k,x in (("tcp",tcp),("rotation",rot),("q",q[t.qa]),("jacobian",jac[:,t.va]),
                            ("sv",sv),("margin",np.minimum(q[t.qa]-t.lo,t.hi-q[t.qa]))):
                    sensors[k].append(x)
                for name in ("top","wrist_cam","front"):
                    j=t.m.camera(name).id
                    sensors[name+"_cal"].append(np.r_[d.cam_xpos[j],d.cam_xmat[j],t.m.cam_fovy[j]])
                    if native_only:
                        continue
                    camera.update_scene(d,camera=name,scene_option=t.opts)
                    sensors[name].append(camera.render().copy())
        rgb=None if native_only else db.arrays("sensor","rgb",**{k:sensors.pop(k) for k in ("top","wrist_cam","front")})
        ts=np.r_[np.arange(0,n,20),n]/600
        u=physical["ctrl"][np.minimum(np.arange(0,n,20)+20,n)-1]
        source=db.arrays("sensor","control",time=ts,v=[*self.qvel,t.d.qvel[t.va]],fsm=[*self.states,row["stop"]],
                         command=u,**sensors)
        db.event("control",task,"sensor",source=source,hz=30,rgb=rgb,render="native packets only" if native_only else "reconstructed post-run",states=len(states))
        flags={}
        if n:
            force=physical["pad"]
            flags.update(one=first(force.max(1)>=.15),both=first(force.min(1)>=.15),
                         load=first(physical["load"]>.08),overload=first(force.max(1)>12))
        event_times={e["state"]:e["sim_s"] for e in reversed(ev)}
        db.arrays("labels","audit",flags=np.asarray([[x[k] for k in ("both","lift","seated","home")] for x in self.audit.rows],bool))
        db.event("evaluation",task,"labels",result=row,first_physics=flags,first_state=event_times,
                 command_sha=digest(self.actions))
        return db.finish(exact=sum(self.match),comparisons=len(self.match),physics=n,frames=len(states),packets=len(self.packets),mujoco=mj.__version__)


def run(args,item,label,save):
    t=args[0]
    a=Classical(*args,item["seed"])
    a.connect("fsm","fsm",None,None,None)
    a.row,a.log={},[]
    db=episode("pilot",item["seed"],item["scene"],item["split"],label) if save else None
    a.tape=Capture(t,a,db) if save else Record(t,a)
    start=perf_counter()
    if save:
        db.arrays("plans","rng",torch_cpu=torch.get_rng_state().numpy(),numpy_keys=np.random.get_state()[1])
        db.event("event",name="rng",python=random.getstate(),numpy_position=np.random.get_state()[2:])
    if save:
        with a.tape.observe():
            row,ev=measure(a,layout(item),item["group"],label)
    else:
        row,ev=measure(a,layout(item),item["group"],label)
    elapsed=perf_counter()-start
    manifest=a.tape.export(row,ev) if save else None
    return row,ev,digest(a.tape.actions),elapsed,manifest,perf_counter()-start


def worker(index):
    torch.set_num_threads(1)
    rows,events,sizes=[],[],[]
    with rig() as args:
        for item in CONFIG["pilot"][index::3]:
            saved=ROOT/f"pilot-{item['seed']}-on"
            if saved.exists():
                verify(saved)
                continue
            space(ROOT)
            control=run(args,item,"off",False)
            before=rng()
            row,ev,sha,wall,m,elapsed=run(args,item,"on",True)
            same=control[2]==sha and all(row[k]==control[0][k] for k in
                   ("initial","reason","stop","complete","strict_complete","steps","collision","recontact","drop"))
            check=verify(saved)
            size=bench(saved)
            size.update(native_equal=m["exact"],native_total=m["comparisons"])
            size.update(sha=filehash(saved/"manifest.json"),commands=sha,same=int(same),rng=int(before==rng()),
                        baseline_s=control[3],observer_s=wall,total_s=elapsed,steps=m["physics"],frames=m["frames"])
            sizes.append(size)
            rows.extend([control[0],row])
            events.extend(control[1]+ev)
        if not index:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,source=CONFIG["source"])))
    return rows,events,sizes


if __name__=="__main__":
    parallel(worker,("trials","events","sizes"))
    pack()
