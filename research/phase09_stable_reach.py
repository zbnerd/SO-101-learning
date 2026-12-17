"""New held-out static reaches. Camera observations drive planning, state is reserved for scoring."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import phase09_clearance as paths
import phase09_support as physics
from phase09_clearance import h, old, policy, prop, scene, scenes, select

TALL = ("bottle","cup")
PAIRS = (("knn","final"), ("ik","final"), ("knn","top"), ("ik","top"))


def plan(planner, target, method, level):
    if level != "final":
        return planner.plan(target,method,level)
    # Use the old intermediate pose. Raise only the endpoint by half the measured height.
    via = paths.waypoints(target,"center")[0]
    goal = paths.waypoints(target,"top")[1]
    if via[2] <= goal[2]:
        return None,"via_below_goal",{}
    joints, err = [], {}
    for i,point in enumerate((via,goal)):
        key = ("via","goal")[i]
        if method=="ik":
            q = planner.solve(point,i)
            if q is None:
                return None,"ik_"+key,err
        elif method=="knn":
            bank = planner.models[i]
            if bank.kneighbors(point[None])[0].max()>.035:
                return None,"sparse_"+key,err
            q = bank.predict(point[None])[0]
        else:
            raise ValueError(method)
        err[key+"_fk_mm"] = 1000*np.linalg.norm(planner.fk(q)-point)
        joints.append(np.r_[q,.047,h.obj.OPEN])
    a,b = joints
    u = np.vstack([paths.interpolate(h.HOME,a,40),paths.interpolate(a,b,28),np.tile(b,(22,1))])
    if not np.all((planner.lo<=u) & (u<=planner.hi)):
        return None,"joint_limit",err
    return u,"ready",err


def review(planner, items, sensor, request, method, level):
    target, status = paths.view_gate(items,sensor,request)
    if target is None:
        return None,None,dict(status=status)
    start = perf_counter()
    cmds,status,err = plan(planner,target,method,level)
    ms = 1000*(perf_counter()-start)
    check = paths.preview(planner.empty,cmds,items) if cmds is not None else dict(status=status)
    if check["status"]!="clear":
        cmds = None
    return cmds,target.position,dict(plan_ms=ms, **err, **check)


def lock(rows):
    def key(pair):
        group = [r for r in rows if (r["method"],r["level"])==pair and r["status"]=="clear"]
        counts = [sum(r["name"]==name for r in group) for name in TALL]
        median = np.median([r["goal_fk_mm"] for r in group]) if group else np.inf
        return min(counts),sum(counts),-median,pair[1]=="final"
    winner = max(PAIRS,key=key)
    return winner if key(winner)[0]>=9 else None


def score(t,u,name,position,seed,level):
    # Oracle scoring only. Top ground truth is the original body centre plus nominal half-height.
    z = t.d.body(name).xpos[2]+.05
    prior, log = old.score(t,u,[name],name,position,seed)
    centre_ok = prior["success"]
    if level in ("top","final"):
        z += scene.cat.SIZES[name][0]/2000.
    for r in log:
        r["objective_dz_mm"] = 1000*abs(r["z"]-z)
    success = (len(log)==90 and not prior["collision"] and not prior["wrong"]
               and prior["shift_mm"]<=2 and prior["gap_mm"]>=30
               and all(r["xy_mm"]<=20 and r["objective_dz_mm"]<=15 and r["step_mm"]<=1 for r in log[-15:]))
    if level=="center":
        assert success==bool(centre_ok)
    prior.update(success=int(success), center_success=centre_ok, objective_dz_mm=log[-1]["objective_dz_mm"])
    return prior,log


def main():
    with_support, = h.INPUT.rglob("support.json")
    support = json.loads(with_support.read_text())
    assert support["source"]==h.digest(Path(physics.__file__)) and support["confirmed"]==list(physics.NAMES)
    path_check, = h.INPUT.rglob("clearance.json")
    assert json.loads(path_check.read_text())["source"]==h.digest(Path(paths.__file__))
    model = policy.load()
    t = scene.Table()
    planner = paths.Planner(scenes.setup())
    planner.calibrate()
    choices, records, trace = [], [], []
    with t.mj.Renderer(t.m, height=192,width=256) as renderer:
        for i,name in enumerate(TALL):
            for j in range(10):
                seed = 1050000+100*i+j
                items,sensor,_ = select.observe_sequence(t,renderer,[prop(name,seed)],seed,model,random=False)
                for method,level in PAIRS:
                    _,_,info = review(planner,items,sensor,name,method,level)
                    choices.append(dict(name=name,seed=seed,method=method,level=level,**info))
        winner = lock(choices)
        print("locked",winner,flush=True)
        h.write("path_validation.csv",choices)
        for i,name in enumerate((*physics.NAMES,"block",*TALL)):
            for j in range(20):
                seed = 1060000+100*i+j
                layout = [prop(name,seed)]
                for version in ("base","candidate"):
                    if name in TALL and version=="candidate" and not winner:
                        continue
                    contact = support["choice"] if version=="candidate" and name not in TALL else "original"
                    method,level = winner if version=="candidate" and name in TALL else ("knn","center")
                    physics.configure(t,contact)
                    # Reflect global multi-contact behaviour in the independent preview.
                    planner.m.opt.enableflags = t.m.opt.enableflags
                    start = perf_counter()
                    items,sensor,ms = select.observe_sequence(t,renderer,layout,seed,model,random=False)
                    cmds,position,info = review(planner,items,sensor,name,method,level)
                    row = dict(name=name,seed=seed,version=version,contact=contact,method=method,
                               level=level,sensor_ms=ms,decision_ms=1000*(perf_counter()-start),
                               command=int(cmds is not None),success=0,center_success=0,
                               collision=0,wrong=0,**info)
                    if cmds is not None:
                        scores, log = score(t,cmds,name,position,seed,level)
                        row.update(scores)
                        trace.extend(dict(version=version,name=name,**r) for r in log)
                    row["total_ms"] = 1000*(perf_counter()-start)
                    records.append(row)
            print(name,[(v,sum(r["success"] for r in records if r["name"]==name and r["version"]==v))
                        for v in ("base","candidate")],flush=True)
            h.write("stable_reach.csv",records)
    if trace:
        h.write("stable_motion.csv",trace)
    summary = dict(source=h.digest(Path(__file__)), support=h.digest(with_support), path=h.digest(path_check),
                   selected=winner, calibration_s=planner.bank_s, frames=len(trace),
                   test=h.digest(h.OUT/"stable_reach.csv"), validation=h.digest(h.OUT/"path_validation.csv"))
    (h.OUT/"stable_reach.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
