"""Render labelled snapshots of independent physics. Paths are FK overlays, never live commands."""
from copy import copy
import hashlib
import json
import cv2
import numpy as np
from phase09_lift import h


def pixels(t,xyz,width,height):
    v=(xyz-t.d.cam_xpos[t.top])@t.d.cam_xmat[t.top].reshape(3,3)
    focal=height/(2*np.tan(np.deg2rad(t.m.cam_fovy[t.top])/2))
    return np.rint([width/2,height/2]-v[:,:2]*[1,-1]*focal/v[:,2:]).astype(np.int32)


def movie(t,pair):
    w,hgt=512,384
    path=h.OUT/"path_preflight.mp4"
    v=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(2*w,hgt))
    assert v.isOpened()
    d=copy(t.d)
    count=max(len(x[3]) for x in pair)
    averages=[]
    with t.mj.Renderer(t.m,height=hgt,width=w) as rr:
        for i in range(count):
            row=[]
            for rec,pts,trace,states in pair:
                j=min(i,len(states)-1)
                d.qpos[:]=states[j]
                t.mj.mj_forward(t.m,d)
                rr.update_scene(d,camera="top",scene_option=t.opts)
                img=cv2.cvtColor(rr.render(),cv2.COLOR_RGB2BGR)
                pix=pixels(t,np.array(pts)[:,:3],w,hgt)
                for k in range(1,len(pix)):
                    cv2.line(img,pix[k-1],pix[k],(24,60,255) if pts[k][-1]<=0 else (0,232,232),2)
                cv2.drawMarker(img,pix[-1],(255,255,255),cv2.MARKER_CROSS,14,2)
                cv2.circle(img,pix[j],4,(255,255,255),-1)
                cv2.rectangle(img,(0,0),(w,53),(25,25,25),-1)
                cv2.rectangle(img,(0,hgt-43),(w,hgt),(25,25,25),-1)
                status=rec["stop"] or rec["contact"] or ("pass" if rec["physical_ok"] else "fail")
                rows=[(20,f'PREFLIGHT  {rec["method"]}  |  {rec["case"]}  |  {rec["seed"]}'),
                      (42,'PLAN  yellow = clear  red = margin hit  + = goal'),
                      (hgt-24,f'goal mm {1000*pts[-1][0]:.0f} {1000*pts[-1][1]:.0f} {1000*pts[-1][2]:.0f}    FK gap {1000*pts[j][-1]:.1f} mm'),
                      (hgt-6,f'Physics {trace[j]["seconds"]:.2f}s   peak slip {trace[j]["slip_mm"]:.2f} mm    '+(status if j==len(states)-1 else "moving"))]
                for y,label in rows:
                    cv2.putText(img,label,(9,y),cv2.FONT_HERSHEY_SIMPLEX,.46,(245,245,245),1,cv2.LINE_AA)
                row.append(img)
            frame=np.hstack(row)
            averages.append(frame.mean())
            v.write(frame)
    v.release()
    cap=cv2.VideoCapture(str(path))
    read=[]
    while True:
        ok,frame=cap.read()
        if not ok:
            break
        read.append(frame.mean())
    cap.release()
    assert len(read)==count and max(abs(np.subtract(averages,read)))<6
    (h.OUT/"movie.json").write_text(json.dumps(dict(frames=count,decoded=len(read),
        fps=30,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),streams=[
        {k:rec[k] for k in ("seed","case","method","planned","physical_ok","contact","stop","substeps")}
        for rec,*_ in pair]),indent=2))
