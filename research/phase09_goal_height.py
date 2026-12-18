"""9p post-test paired height audit. No observation from this file authorizes motion."""
from pathlib import Path
from time import sleep

import numpy as np

from phase09_compare import ScoredStream, h, parallel, rig
from phase09_goal_residual import Paired
from phase09_lift_audit import angle


def bottom(center, rotation, half):
    """Minimum world z over all corners of an oriented box."""
    return center[2]-abs(rotation[2])@half


def yaw_frame(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def estimate(tcp, wrist, width, axis, xy):
    # Table z=0 and a stationary, upright cube at close. No future observations.
    rel = wrist.T@(np.r_[xy,width/2]-tcp)
    return rel,wrist.T@yaw_frame(axis),np.full(3,width/2)


def project(tcp, wrist, held, floor):
    offset,rotation,half = held
    return bottom(tcp+wrist@offset,wrist@rotation,half)-floor


class HeightAudit(ScoredStream):
    def __init__(self,t,manager):
        super().__init__(t,manager)
        shape = manager.rec["shape"]
        self.base = t.m.geom("bin_floor" if shape=="round_bin" else "bin_0").id
        self.half = t.m.geom("block_shape").size.copy()
        self.samples = []
        self.min_gap = np.inf
        self.peak = 0.
        self.touch = 0
        self.low = 0

    def mj_step(self,m,d):
        super().mj_step(m,d)
        if d is not self.t.d:
            return
        t = self.t
        state = self.manager.c.state
        if state=="PLACE" or self.steps%20==0:
            obj = d.body("block")
            cube = obj.xmat.reshape(3,3)
            floor = d.geom_xpos[self.base,2]+m.geom_size[self.base,1 if
                    self.manager.rec["shape"]=="round_bin" else 2]
            gap = bottom(obj.xpos,cube,self.half)-floor
            if state=="PLACE":
                self.min_gap = min(self.min_gap,gap)
                self.peak = max(self.peak,self.load)
                self.touch += int(self.load>0)
                self.low += 1
        if self.steps%20:
            return
        tcp = t.tcp()
        wrist = d.body("gripper").xmat.reshape(3,3)
        rel = obj.xpos-tcp
        self.samples.append((state,tcp.copy(),wrist.copy(),rel.copy(),cube.copy(),gap,floor,
                             self.load))


def report(a,rec,complete):
    tape = a.tape
    info = dict(seed=a.seed,mode=a.mode,shape=rec["shape"],entry=a.row["entry"])
    rows = tape.samples
    assert len(rows)==len(tape.audit.rows)
    distances = [x["distance_mm"] for x in tape.audit.rows]
    minimum = int(np.argmin(distances))
    indices = {key:max(i for i,x in enumerate(rows) if x[0]==key)
               for key in ("DESCEND","GRASP","LIFT","VERIFY_HOLD","TRANSPORT","PLACE")}
    _,tcp0,w0,rel0,r0,*_ = rows[indices["GRASP"]]
    estimate0 = estimate(tcp0,w0,rec["width_mm"]/1000,rec["axis_est"],
                         [rec["x_est"],rec["y_est"]])
    true0 = (w0.T@rel0,w0.T@r0,tape.half)
    summary = dict(**info,reason=rec["reason"],complete=complete,closest_mm=min(distances),
                   min_frame=minimum,minimum_state=rows[minimum][0],trim=rec["trim"],
                   min_bottom_mm=1000*tape.min_gap,peak_load_n=tape.peak,
                   loaded_steps=tape.touch,place_steps=tape.low,
                   last_min_n=min(a.loads[-4:]),last_max_n=max(a.loads[-4:]),
                   floor_est_mm=1000*rec["arr_floor"],push_mm=rec["push_mm"],
                   width_est_mm=rec["width_mm"],qualified=rec["qualified"])
    out = []
    for key,i in [*indices.items(),("MINIMUM",minimum)]:
        state,tcp,w,rel,r,gap,floor,load = rows[i]
        x,y,z = 1000*(w.T@rel)
        row = dict(**info,event=key,state=state,frame=i,end_s=(i+1)/30,
                   tcp_z_mm=1000*tcp[2],cube_z_mm=1000*(tcp+rel)[2],
                   dz_mm=1000*rel[2],horizontal_mm=1000*np.linalg.norm(rel[:2]),
                   distance_mm=distances[i],local_x_mm=x,local_y_mm=y,local_z_mm=z,
                   drift_mm=1000*np.linalg.norm(w.T@rel-true0[0]),
                   turn_deg=angle(w.T@r,true0[1]),extent_mm=1000*(abs(r[2])@tape.half),
                   reach_mm=1000*(abs(r[2])@tape.half-rel[2]))
        np.testing.assert_allclose(row["distance_mm"],1000*np.linalg.norm(rel),atol=1e-8)
        if key in ("TRANSPORT","PLACE"):
            row.update(floor_mm=1000*floor,gap_mm=1000*gap,load_n=load,
                       rigid_gap_mm=1000*project(tcp,w,true0,floor),
                       estimate_mm=1000*project(tcp,w,estimate0,rec["arr_floor"]))
        out.append(row)
    return summary,out


class Trial(Paired):
    def support(self,loads):
        super().support(loads)
        self.loads = list(loads)


def worker(index):
    sleep(.6*index)
    source, = Path("/kaggle/input").rglob("segments.csv")
    weights = dict(np.load(source.with_name("goal.npz")))
    summary,events = [],[]
    with rig() as args:
        for seed in range(2964000+index,2964012,3):
            for mode in ("fsm","goal"):
                a = Trial(*args,seed)
                a.mode,a.model_bc = mode,None if mode=="fsm" else weights
                a.row,a.log = {},[]
                a.tape = HeightAudit(a.t,a)
                rec,tape = a.perform(home=True)
                clean = rec["end"]=="COMPLETE" and not (
                    rec["unexpected"] or rec["drop"] or rec["collision"])
                result = tape.audit.result(clean)
                row,measurements = report(a,rec,result["complete"])
                print(row,flush=True)
                summary.append(row)
                events.extend(measurements)
    return summary,events


if __name__=="__main__":
    parallel(worker,("height_trials","height_events"))
