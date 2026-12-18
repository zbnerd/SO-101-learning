"""Static independent prerequisites only. No second grasp or task environment resets."""
import numpy as np
from phase09_place_task import bins,rig,fb,h,scan,Sensors
from phase09_withdraw_fusion import fusion

cam=bins.cam


def incremental(before,after,known,unchanged,visible):
    """Advisory only. No transport authorization from a load difference."""
    if not known or not visible or not unchanged:
        return False
    if len(before)<30 or len(after)<30 or not np.isfinite([*before,*after]).all():
        return False
    if not (.17<np.median(before)<.34 and np.ptp(before)<.03 and np.ptp(after)<.03):
        return False
    return bool(.17<np.median(after)-np.median(before)<.34)


def assess(t,r,p,model,seed,occupied,other_xy=(.23,.09)):
    kind=("round_bin","square_bin")[seed%2]
    cube,dest=bins.layout(seed,kind)
    other=cam.scene.prop("second_block",dest["xy"] if occupied else other_xy,0)
    t.configure(seed,False)
    t.place([cube,other,dest])
    if occupied:
        # Independent initial condition above the floor, before the first integration.
        t.d.joint("second_block_free").qpos[2]=.019
        t.mj.mj_forward(t.m,t.d)
    sensor=Sensors(t)
    loads=[]
    for i in range(60):
        for _ in range(20):
            t.mj.mj_step(t.m,t.d)
        loads.append(sensor.read(t)[2])
    t.mj.mj_forward(t.m,t.d)
    track=cam.policy.Tracker()
    for i in range(3):
        now,orphan,*_=cam.servo.watch.sample(t,r,model,seed,i)
        items=track.update([x.item for x in now])
    _,(b,why)=bins.observe(t,r,seed,4)
    visible=[x for x in items if x.class_name=="block" and x.streak>=3 and x.confirmed]
    target,reason=cam.policy.choose(items,"block")
    rec=dict(seed=seed,condition="occupied" if occupied else "pair",bin=why,
             count=len(visible),ambiguous=reason,orphan=orphan,selected=0,route=0,
             load=np.median(loads[-30:]),spread=np.ptp(loads[-30:]),permit=0)
    rec.update(tracks="|".join(f"{x.object_id}/{x.class_name}/{x.status}/{x.streak}/{int(x.confirmed)}" for x in items))
    if not occupied and len(visible)==2 and not orphan:
        # Explicit command to choose the leftmost image track, never a simulator ID.
        left=min(visible,key=lambda o:o.bbox[0])
        target,reason=cam.policy.choose(items,"block",left.object_id)
        if target is not None and b is not None and b.status=="clear" and len(items)==3:
            rec.update(selected=1,track=target.object_id)
            obs=next(x for x in now if x.item is target)
            u,_,status=cam.route(p,fb.Robot.read(t),items,cam.geo.proposals(obs))
            rec.update(route=int(u is not None),plan=status)
    if occupied and b is not None:
        xyz=np.vstack(scan.depths(t,r,seed,0))
        interior=xyz[scan.edge(xyz,b)>.009]
        high=interior[(interior[:,2]>.010)&(interior[:,2]<.045)]
        floor=interior[(interior[:,2]>.002)&(interior[:,2]<.008)]
        # A 2-D patch test from 3-D observations, never clearance for an open gripper.
        offsets=np.array([[.055,0],[-.055,0],[0,.055],[0,-.055]])
        slots=b.center+offsets
        def nearby(points,slot):
            return np.sum(np.linalg.norm(points[:,:2]-slot,axis=1)<.032)
        rec.update(raised=len(high),patches=sum(nearby(high,x)==0 and nearby(floor,x)>=30
                   and scan.edge(x,b)>.032 for x in slots))
    zero=loads[-30:]
    rec.update(legacy_empty=int(fusion(zero,[.255]*60,True,.48,[0,0])["load_only"]),
               legacy_carry=int(max(zero)<=.02))
    return rec,zero


def check():
    rows,signals=[],[]
    with rig() as inputs:
        for seed in range(2831000,2831006):
            for occupied in (False,True):
                row,x=assess(*inputs,seed,occupied)
                rows.append(row)
                if not occupied:
                    continue
                for kind,change in (("known",.255),("unknown",.255),("moved",.255),
                                   ("drift",np.linspace(0,.255,30)),("missing",0.),("hidden",.255)):
                    # Synthetic load step over measured baseline, no added simulated cube.
                    ok=incremental(x,np.asarray(x)+change,kind!="unknown",kind!="moved",kind!="hidden")
                    signals.append(dict(seed=seed,kind=kind,expected=int(kind=="known"),advisory=int(ok)))
    return rows,signals

def diagnostic():
    """Vary only second placement after a two-track refusal. No actuator dispatch."""
    rows=[]
    with rig() as inputs:
        for seed in range(2831000,2831006):
            for location in ((.23,.09),(.32,.28),(.12,.22)):
                rec,_=assess(*inputs,seed,False,location)
                rec.update(second_x=location[0],second_y=location[1])
                rows.append(rec)
    h.write("tracks.csv",rows)
