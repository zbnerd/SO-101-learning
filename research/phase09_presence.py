"""Camera-only presence in a declared search cell. Labels are used only after decisions."""
import copy
import json
from enum import Enum
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from phase09_reobserve import Table, policy, h, scene, detect


class Visibility(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    PARTIALLY_OCCLUDED = "PARTIALLY_OCCLUDED"
    FULLY_OCCLUDED = "FULLY_OCCLUDED"
    SELF_OCCLUDED = "SELF_OCCLUDED"
    UNKNOWN = "UNKNOWN"
    UNCERTAIN = "UNCERTAIN"
    OUT_OF_VIEW = "OUT_OF_VIEW"
    LOST = "LOST"


def decide(covered, arm, external, pixels, support, label, tracked=False):
    v = Visibility
    if not covered:
        return v.OUT_OF_VIEW
    if arm:
        return v.SELF_OCCLUDED
    if external:
        if pixels:
            return v.PARTIALLY_OCCLUDED
        return v.FULLY_OCCLUDED if support else v.UNCERTAIN
    if not pixels:
        if tracked:
            return v.LOST
        return v.UNCERTAIN if support else v.ABSENT
    if label == "unknown":
        return v.UNKNOWN
    return v.PRESENT if support and label == "visible" else v.UNCERTAIN


def evidence(z, ref, base, cam, center):
    yy, xx = np.indices(z.shape)
    rays = cam.rays(np.c_[xx.ravel(), yy.ravel()])
    points = cam.origin+rays*(-cam.origin[2]/rays[:, 2:3])
    roi = (abs(points[:, :2]-center)<.034).all(1).reshape(z.shape)
    inside = roi.any() and not (roi[[0,-1]].any() or roi[:,[0,-1]].any())
    def high(depth):
        return (cam.origin[2]+rays[:,2].reshape(z.shape)*depth)>.09
    upper = high(ref)
    return inside, np.sum(roi & high(base)), np.sum(roi & upper & ~high(base)), np.sum(
        roi & (ref-z>.002) & ~upper)


def support_count(z, ref, cam, center):
    p = policy.cloud((None,z,None,ref,cam))
    return int(np.sum((abs(p[:,:2]-center)<.035).all(1) & (p[:,2]>.003) & (p[:,2]<.08)))


def rig(t):
    t.configure(22,False)
    m, d = t.m, copy.copy(t.d)
    rows = []
    for angle in np.r_[np.linspace(t.lo[5], t.hi[5], 21), h.obj.OPEN]:
        d.qpos[t.qa[5]] = angle
        t.mj.mj_forward(m,d)
        rows.append(dict(rad=angle, gap_mm=h.gap_distance(m,d,t.pads)*1000))
    h.write("jaw_fk.csv",rows)
    return dict(ctrl=np.c_[t.lo,t.hi].tolist(), joint=m.jnt_range[m.actuator_trnid[t.ua,0]].tolist(),
                pad_size_mm=(2000*m.geom_size[t.pads]).tolist(), home=h.HOME.tolist(),
                tcp=t.tcp().tolist(), pads=t.d.geom_xpos[t.pads].tolist(), mujoco=t.mj.__version__)


def main():
    model = policy.load()
    t = Table()
    spec = rig(t)
    rows = []
    fig, axes = plt.subplots(2,4,figsize=(13,6))
    with t.mj.Renderer(t.m, height=192, width=256) as r:
        views = ("top","front","wrist_cam")
        for split, n, start in (("validation",3,1810000),("test",8,1820000)):
            for j, kind in enumerate(("clear","absent","partial","full","arm","unknown","lost","outside")):
                for i in range(n):
                    seed = start+100*j+i
                    q = t.configure(seed,False)
                    rng = np.random.default_rng(seed)
                    _, base, cam = t.capture(r)
                    cell = np.array([.18,.145])
                    if kind == "arm":
                        tcp = t.tcp()
                        cell = tcp[:2]+(tcp[:2]-cam.origin[:2])*tcp[2]/(cam.origin[2]-tcp[2])
                    if kind == "outside":
                        cell = np.array([.68,.22])
                    xy = cell + rng.uniform(-.006,.006,2)
                    if kind in ("partial","full"):
                        plate = xy+(cam.origin[:2]-xy)*(.18/cam.origin[2])
                        plate[0] += .08 if kind=="partial" else 0
                        t.m.geom("shade").pos[:] = [*plate,.18]
                        t.clear(q)
                        t.mj.mj_forward(t.m,t.d)
                    name = ("puck","cross")[i%2] if kind=="unknown" else "block"
                    layout = [] if kind in ("absent","lost") else [scene.prop(name,xy,i%7,rng.uniform(-2,2))]
                    refs = {k:t.capture(r,camera=k)[1] for k in views}
                    t.place(layout)
                    begin = perf_counter()
                    data = {k:t.capture(r,camera=k)[1:] for k in views}
                    obs,_ = detect(data,refs,model)
                    z, cam = data["top"]
                    inside,arm,ext,pix = evidence(z,refs["top"],base,cam,cell)
                    front,wrist = [support_count(data[k][0],refs[k],data[k][1],cell) for k in views[1:]]
                    label = "missing"
                    if len(obs)==1 and np.max(abs(obs[0].position[:2]-cell))<.035:
                        label = obs[0].status if obs[0].class_id>=0 else "unknown"
                    prediction = decide(inside,arm,ext,pix,max(front,wrist)>=2,label,kind=="lost")
                    elapsed = 1000*(perf_counter()-begin)
                    # A second overhead viewpoint, only for a blocked view. No commands to the robot.
                    recovered, extra = False, 0.
                    if prediction in (Visibility.SELF_OCCLUDED,Visibility.FULLY_OCCLUDED,
                                      Visibility.PARTIALLY_OCCLUDED,Visibility.UNCERTAIN):
                        tick = perf_counter()
                        t.m.cam_pos[t.top,:2] += [.32,0.]
                        t.mj.mj_forward(t.m,t.d)
                        cam2,ref2 = t.snapshot(r,seed,1)
                        fresh,left = detect(cam2,ref2,model)
                        recovered = len(fresh)==1 and fresh[0].class_name=="block" and (
                            fresh[0].status=="visible" and fresh[0].confirmed and not left)
                        extra = 1000*(perf_counter()-tick)
                        t.m.cam_pos[t.top] = t.pos
                        t.mj.mj_forward(t.m,t.d)
                    truth = ("PRESENT","ABSENT","PARTIALLY_OCCLUDED","FULLY_OCCLUDED",
                             "SELF_OCCLUDED","UNKNOWN","LOST","OUT_OF_VIEW")[j]
                    rows.append(dict(split=split,seed=seed,case=kind,truth=truth,prediction=prediction.value,
                        top_pixels=int(pix),arm=arm,external=ext,front=front,wrist=wrist,
                        raw=obs[0].class_name if len(obs)==1 else "-",baseline=int(label=="visible"),
                        grant=int(prediction==Visibility.PRESENT and len(obs)==1 and obs[0].class_name=="block"),
                        ms=elapsed,recheck_ms=extra,recovered=int(recovered),
                        visible_gt=int(t.label(r,name).sum())))
                    if split=="test" and i==0:
                        ax=axes.flat[j]
                        ax.imshow(scene.four.sense(t.mj,t.m,t.d,t.opts,r,"top")[0])
                        ax.set_title(kind+" / "+prediction.value,fontsize=9)
                        ax.axis("off")
    fig.tight_layout()
    fig.savefig(h.OUT/"presence.png",dpi=130)
    h.write("presence.csv",rows)
    (h.OUT/"rig.json").write_text(json.dumps(spec,indent=2))


if __name__=="__main__":
    main()
