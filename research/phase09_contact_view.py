"""Render an audited pair from saved 30 Hz commands after the evaluation. Kaggle only."""
import copy
import csv
import json

import cv2
import numpy as np

from phase09_contact import initial, cam, h


def main():
    with (h.OUT/"contact.csv").open() as stream:
        summary=list(csv.DictReader(stream))
    with (h.OUT/"pinch_trace.csv").open() as stream:
        logs=list(csv.DictReader(stream))
    pair=("visual","adaptive")
    common=[row["seed"] for row in summary if row["method"]==pair[0] and row["status"]=="finished"
            and any(r["method"]==pair[1] and r["seed"]==row["seed"] and r["status"]=="finished"
                    for r in summary)]
    if not common:
        print("No comparable complete pair")
        return
    seed=common[0]
    t,model=cam.ParkedRig(),cam.policy.load()
    t.background=cam.Table()
    t.background.configure(1,False)
    t.background.place([])
    p=cam.paths.Planner(cam.trial.scenes.setup())
    p.m.opt.enableflags=t.m.opt.enableflags
    with t.mj.Renderer(t.m,height=192,width=256) as r, t.mj.Renderer(
            t.background.m,height=192,width=256) as empty:
        t.blank_renderer=empty
        pre,status=initial(t,r,model,p,int(seed))
        assert pre is not None, status
    saved=copy.copy(t.d)
    v=t.mj.MjvCamera()
    t.mj.mjv_defaultCamera(v)
    v.lookat[:]=[.177,.15,.049]
    v.distance=.235
    v.azimuth=52.
    v.elevation=-25.
    # Render-only near plane. The observations and all commands are already frozen.
    t.m.vis.map.znear=.001
    clips=[]
    peak=0.
    with t.mj.Renderer(t.m,height=360,width=480) as r:
        for method,title in zip(pair,("Fixed closure","Compensated + adaptive")):
            t.d=copy.copy(saved)
            frames=[]
            for row in logs:
                if row["method"]!=method or row["seed"]!=seed:
                    continue
                cmd=[float(row[k+"_cmd"]) for k in ("pan","lift","elbow","flex","roll","jaw")]
                t.d.ctrl[t.ua]=cmd
                t.mj.mj_step(t.m,t.d,nstep=int(row["substeps"]))
                t.mj.mj_forward(t.m,t.d)
                for pnt,prefix in ((t.tcp(),""),(t.d.body("block").xpos,"cube_")):
                    peak=max(peak,np.linalg.norm(pnt-[float(row[prefix+k]) for k in "xyz"]))
                r.update_scene(t.d,camera=v,scene_option=t.opts)
                frame=r.render()[...,::-1].copy()
                frame[:45]=[45,31,23]
                frame[-32:]=[45,31,23]
                cv2.putText(frame,title,(14,30),cv2.FONT_HERSHEY_SIMPLEX,.72,(214,245,240),2,cv2.LINE_AA)
                caption=(f"{row['stage']}   {float(row['gap_mm']):.1f} mm   "
                         f"L {float(row['left']):.2f} N    R {float(row['right']):.2f} N")
                cv2.putText(frame,caption,(12,350),cv2.FONT_HERSHEY_SIMPLEX,.55,(200,240,245),1,cv2.LINE_AA)
                frames.append(frame)
            clips.append(frames)
    assert peak<1e-6 and all(clips)
    movie=h.OUT/"contact_comparison.mp4"
    writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*"mp4v"),30,(960,360))
    n=max(map(len,clips))
    for i in range(n):
        writer.write(np.hstack([c[min(i,len(c)-1)] for c in clips]))
    writer.release()
    cap=cv2.VideoCapture(str(movie))
    decoded=0
    while cap.read()[0]:
        decoded+=1
    cap.release()
    assert n==decoded
    (h.OUT/"replay.json").write_text(json.dumps(dict(seed=int(seed),methods=pair,
        frame_counts=list(map(len,clips)),decoded=decoded,max_error_m=peak,sha=h.digest(movie)),indent=2))


if __name__=="__main__":
    main()
