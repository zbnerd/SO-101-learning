"""Two-view estimates during unmodified motion. Ground truth is confined to the test fixture."""
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

import phase09_feedback as fb
from phase09_reobserve import Table, detect, h, paths, policy, prop, scene, select, trial


def initial(t, renderer, model, seed, pair=False):
    layout = [prop("block",seed)]
    if pair:
        layout = [scene.prop(name,[.16 + .01*np.cos(seed), side*.14],2,seed%5)
                  for name,side in zip(("block","second_block"),(1,-1))]
    items, sensor, _ = select.observe_sequence(t, renderer, layout, seed, model, random=False)
    requested = None
    if pair:
        cubes = sorted([o for o in items if o.class_name=="block"],key=lambda o:o.bbox[0])
        if len(cubes)!=2 or cubes[0].bbox[2]>=cubes[1].bbox[0]:
            return None, items, "pair_missing"
        requested = cubes[seed%2].object_id
    picked, why = policy.choose(items,"block",requested)
    if picked is None:
        return None, items, why
    if any(o.status!="visible" or o.uncertainty_mm is None for o in items):
        return None, items, "uncertain_scene"
    if np.any((sensor[3]-sensor[1]>.002) & ~np.logical_or.reduce([o.mask for o in items])):
        return None, items, "unexplained_depth"
    return picked, items, "allow"


def front_patch(data, refs, obj):
    depth, cam = data["front"]
    xyz = policy.cloud((None,depth,None,refs["front"],cam))
    # The observed top plane initializes the template. No nominal object pose.
    near = np.linalg.norm(xyz[:,:2]-obj.position[:2],axis=1)<.039
    patch = xyz[near & (abs(xyz[:,2]-obj.top[2])<.0025)]
    if len(patch)<6:
        return None
    return len(patch), np.median(patch,axis=0), np.ptp(patch[:,:2],axis=0)


def support(refs, data, obj):
    # Look for robot geometry projecting into the target area in the robot-only reference.
    cam = data["top"][1]
    xyz = (obj.top-cam.origin) @ cam.rotation
    rows, cols = cam.shape
    scale = rows / (2*np.tan(np.deg2rad(cam.fovy/2)))
    x,y = np.rint([(cols-1)/2-scale*xyz[0]/xyz[2], (rows-1)/2+scale*xyz[1]/xyz[2]]).astype(int)
    crop = refs["top"][max(0,y-8):y+9, max(0,x-8):x+9]
    return bool(np.any(crop < -xyz[2]-.02))


class Anchor:
    def __init__(self, items, data, refs):
        self.origin = items
        self.front = [front_patch(data,refs,o) for o in items]

    def estimate(self, snapshot, model):
        data, refs = snapshot
        detected, orphan = detect(data,refs,model)
        reason = fb.associate(self.origin,detected,orphan,.015)
        if reason=="ok":
            return detected,"top"
        # A single known shape may be truncated by the arm. A new obstacle is a veto.
        if len(self.origin)!=1 or not support(refs,data,self.origin[0]):
            return [],reason
        obj = self.origin[0]
        mask = refs["top"]-data["top"][0] > .002
        y,x = np.nonzero(mask)
        cam = data["top"][1]
        points = cam.origin+cam.rays(np.column_stack((x,y)))*data["top"][0][y,x,None]
        if (np.any(np.linalg.norm(points[:,:2]-obj.position[:2],axis=1)>.039)
                or np.any(points[:,2]>obj.top[2]+.004)):
            return [],"foreign_surface"
        src, dst = self.front[0], front_patch(data,refs,obj)
        if not src or not dst or not .72 <= dst[0]/src[0] <= 1.35:
            return [],"front_count"
        delta = dst[1]-src[1]
        if np.linalg.norm(delta)>.016 or np.any(abs(src[2]-dst[2])>.008):
            return [],"front_shape"
        item = copy(obj)
        item.position = obj.position+delta
        item.top = obj.top+delta
        item.mask = mask
        return [item],"front"


def disturb(t):
    # External test fixture. No state reset and no change to robot joints.
    t.d.joint("block_free").qpos[0] += .012
    t.mj.mj_forward(t.m,t.d)


def validation(t, renderer, model, planner, kind, seed):
    target, items, why = initial(t,renderer,model,seed,kind=="pair")
    if target is not None:
        u, why, _ = planner.plan(target,"knn","center")
        if u is not None:
            why = paths.preview(planner.empty,u,items)["status"]
    if why!="clear":
        return [dict(kind=kind,seed=seed,frame=0,reason=why)]
    anchor = Anchor(items,*t.snapshot(renderer,seed,0))
    logs = []
    # Pair request is left or right in the image. The rendered ID ranks are for scoring only.
    requested = "block"
    if kind=="pair":
        requested = sorted(["block","second_block"],key=lambda n:np.nonzero(t.label(renderer,n))[1].min())[seed%2]
    for frame,cmd in enumerate(u,1):
        t.d.ctrl[t.ua] = cmd
        t.mj.mj_step(t.m,t.d,nstep=h.obj.SUBSTEPS)
        if kind=="shift" and frame==8:
            disturb(t)
        if frame%3 or (frame>30 and frame%15):
            continue
        t.mj.mj_forward(t.m,t.d)
        start = perf_counter()
        now, reason = anchor.estimate(t.snapshot(renderer,seed,frame),model)
        ms = 1000*(perf_counter()-start)
        pick = next((o for o in now if o.object_id==target.object_id),None)
        err = 1000*np.linalg.norm(t.d.body(requested).xpos-pick.position) if pick else None
        logs.append(dict(kind=kind, seed=seed,frame=frame,reason=reason,error_mm=err,
                         correct=int(bool(pick) and err<=10),wrong=int(bool(pick) and err>10),latency_ms=ms))
    return logs


def lock(rows):
    windows = []
    for end in (12,18,24,30):
        sample = [r for r in rows if 6<=r["frame"]<=end]
        moved = [r for r in sample if r["kind"]=="shift" and r["frame"]>8]
        def good(group):
            return (len(set(r["seed"] for r in group))>=8 and not any(r["wrong"] for r in group)
                    and sum(r["correct"] for r in group)>=.9*len(group))
        if good(sample) and good(moved):
            windows.append(end)
    return max(windows,default=0)


def main():
    t, model = Table(), policy.load()
    planner = paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags = t.m.opt.enableflags
    planner.calibrate()
    joblib.dump(planner.models,h.OUT/"servo_banks.joblib")
    rows = []
    with t.mj.Renderer(t.m,height=192,width=256) as renderer:
        for i,kind in enumerate(["static","shift","pair"]):
            for j in range(12 if i<2 else 6):
                rows.extend(validation(t,renderer,model,planner,kind,1110000+i*100+j))
            h.write("track.csv",rows)
            print(kind,lock(rows),flush=True)
    summary = dict(source=h.digest(Path(__file__)),bank=h.digest(h.OUT/"servo_banks.joblib"),
                   end=lock(rows), csv=h.digest(h.OUT/"track.csv"), calibration_s=planner.bank_s)
    (h.OUT/"track.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
