"""Kaggle-only replay of measured states, synchronized demonstration and annotated video."""
from copy import copy
import hashlib
import json
import cv2
import numpy as np
from phase09_place_task import h,rig,trial
from phase09_carry_check import labels


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence(t,tape):
    d=copy(t.d)
    for i,q in enumerate(tape.qpos):
        d.qpos[:]=q
        d.time=tape.frames[i]["time"]
        t.mj.mj_forward(t.m,d)
        assert np.linalg.norm(d.geom_xpos[t.pads].mean(0)-[tape.frames[i][k] for k in "xyz"])<1.e-6
        yield d


def demo(t,tape,row):
    """30 Hz observation at t, followed by all 20 controls over [t,t+1/30)."""
    top,wrist,depth=[],[],[]
    with t.mj.Renderer(t.m,height=96,width=128) as cam:
        for d in sequence(t,tape):
            for key,frames in [("top",top),("wrist_cam",wrist)]:
                cam.update_scene(d,camera=key,scene_option=t.opts)
                frames.append(cam.render().copy())
            cam.enable_depth_rendering()
            cam.update_scene(d,camera="top",scene_option=t.opts)
            depth.append(cam.render().copy())
            cam.disable_depth_rendering()
    def columns(keys):
        return np.array([[x[k] for k in keys.split()] for x in tape.frames],np.float32)
    steps=np.asarray(tape.actions).reshape(-1,20,6)
    n=len(top)
    timestamps=np.array([x["time"] for x in tape.frames])
    assert np.max(abs(timestamps-20*t.m.opt.timestep*np.arange(n)))<1e-8
    out=h.OUT/"demonstration.npz"
    force=columns("left right")
    np.savez_compressed(out,timestamp=timestamps,frame_index=np.arange(n),top=np.asarray(top),
        wrist=np.asarray(wrist),depth=np.asarray(depth),q=np.array(tape.qpos)[:,t.qa],
        velocity=np.array(tape.qvel),tcp=columns("x y z qw qx qy qz"),pad_n=force,
        bilateral=np.min(force,axis=1)>=.15,action=steps[:,-1],subcommands=steps,
        jaw_command=steps[:,-1,5],stage=np.array([x["stage"] for x in tape.frames]),
        target="block-track-0",destination=row["name"]+"-track-0",
        instruction="큐브를 통 안에 놓아라.",terminal=np.arange(n)==n-1)
    with np.load(out,allow_pickle=False) as data:
        assert np.array_equal(data["action"],steps[:,-1]) and np.isfinite(data["depth"]).all()
        for name in ("top","wrist","depth","q","velocity","action","subcommands","tcp","pad_n","stage"):
            assert len(data[name])==n
        assert data["top"].shape==data["wrist"].shape==(n,96,128,3)
        assert data["depth"].shape==(n,96,128)
        assert data["wrist"].std()>0 and data["top"].std()>0
    h.write("demo_labels.csv",[dict(frame=i,time=f["time"],cx=f["cx"],cy=f["cy"],cz=f["cz"],
        terminal_physical=row["physical"] if i==n-1 else "",terminal_strict=row["strict"] if i==n-1 else "")
        for i,f in enumerate(tape.frames)])
    return dict(seed=row["seed"],frames=n,seconds=row["duration"],sha256=digest(out),
                shape=row["shape"],actual_dt=t.m.opt.timestep*20)


def write_movie(name,streams):
    path=h.OUT/(name+".mp4")
    w,ht=streams[0][0].shape[1],streams[0][0].shape[0]
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),15,(w*len(streams),ht))
    assert writer.isOpened()
    pattern=[]
    for i in range(max(map(len,streams))):
        panel=np.hstack([f[min(i,len(f)-1)] for f in streams])
        writer.write(panel)
        pattern.append(cv2.resize(panel,(40,24),interpolation=cv2.INTER_AREA))
    writer.release()
    cap=cv2.VideoCapture(str(path))
    read=[]
    while True:
        ok,frame=cap.read()
        if not ok:
            break
        read.append(cv2.resize(frame,(40,24),interpolation=cv2.INTER_AREA))
    fps=cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert len(pattern)==len(read) and abs(fps-15)<.001
    error=abs(np.array(pattern,float)-np.array(read)).mean(axis=(1,2,3))
    assert error.max()<8
    return dict(frames=len(read),fps=fps,source_frames=[len(f) for f in streams],
                max_mae_40x24=float(error.max()),sha256=digest(path))


def film(t,r,row,tape,short=False):
    frames=[]
    for i,d in enumerate(sequence(t,tape)):
        f=tape.frames[i]
        stage=f["stage"]
        if (short and stage not in ("lower","open","withdraw")) or (i%2 and i<len(tape.frames)-1):
            continue
        r.update_scene(d,camera="top",scene_option=t.opts)
        top=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
        r.update_scene(d,camera="front",scene_option=t.opts)
        front=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
        if short:
            # Two magnified views centred on the observed destination.
            for im,name in [(top,"top"),(front,"front")]:
                j=t.m.camera(name).id
                v=(np.array([row["arr_x"],row["arr_y"],.04])-d.cam_xpos[j])@d.cam_xmat[j].reshape(3,3)
                uv=np.rint([128,96]-v[:2]*[1,-1]*96/(v[2]*np.tan(np.deg2rad(t.m.cam_fovy[j])/2)))
                x,y=np.clip(uv,[48,36],[208,156]).astype(int)
                im[:]=cv2.resize(im[y-36:y+36,x-48:x+48],(256,192),interpolation=cv2.INTER_CUBIC)
        img=np.full((440,512,3),(38,30,23),np.uint8)
        img[68:260]=np.hstack((top,front))
        grip="both" if min(f["left"],f["right"])>.15 else "free" if max(f["left"],f["right"])<.15 else "one"
        end=(row["end"]+"  physical="+str(row["physical"])) if i==len(tape.frames)-1 else "pending"
        texts=[(24,f'MUJOCO    {row["shape"]}     {row["seed"]}    open {row["release"]}'),
               (50,f'{stage.upper()}    {f["time"]:.2f}s    frame {i}     top / front'),
               (284,'cube XYZ (mm, audit)    '+'   '.join(f'{1000*f[k]:.1f}' for k in ("cx","cy","cz"))),
               (311,f'bin estimate XY (mm)    {1000*row["x"]:.1f}   {1000*row["y"]:.1f}'),
               (338,f'pad L / R (N)     {f["left"]:.2f}   /   {f["right"]:.2f}       {grip}'),
               (368,f'floor mode  {row["floor_mode"]}      jaw  {f["jaw"]:.3f} rad'),
               (405,'End   '+end)]
        for y,label in texts:
            cv2.putText(img,label,(14,y),cv2.FONT_HERSHEY_SIMPLEX,.54,
                (110,213,241) if y in (50,405) else (247,247,247),1,cv2.LINE_AA)
        if i==len(tape.frames)-1 and row["end"]=="sticky":
            cv2.putText(img,"Abort after last frame: pad >= 0.15 N",(14,428),
                        cv2.FONT_HERSHEY_SIMPLEX,.50,(100,150,255),1,cv2.LINE_AA)
        if i==len(tape.frames)-1:
            frames.extend([img]*15)
        frames.append(img)
    return frames


def main():
    rows=[]
    contacts=[]
    movies={}
    full=[]
    openings=[]
    trace=[]
    with rig() as (t,r,p,model):
        for seed,mode,level in [(2601000,"B","depth"),(2601003,"B","depth"),
                                (2601000,"A","depth"),(2601000,"C","depth"),
                                (2601003,"B","fixed"),
                                *((s,"B","depth") for s in (2611001,2611002,2611004,2611016,2611024))]:
            row,tape=trial(t,r,p,model,seed,"B",mode,level)
            rows.append(row)
            h.write("replay.csv",rows)
            if row["end"]=="sticky":
                assert seed>=2611000 and not row["withdraw"]
                ids=labels(t)
                hits=[]
                for k,(a,b) in enumerate(t.d.contact.geom):
                    pair={ids[a],ids[b]}
                    if "pad" in pair:
                        w=np.zeros(6)
                        t.mj.mj_contactForce(t.m,t.d,k,w)
                        hits.append(dict(seed=seed,time=t.d.time,withdraw_frames=sum(
                            g["stage"]=="withdraw" for g in tape.frames),tcp_z=t.tcp()[2],
                            pitch=np.pi/2-sum(t.d.qpos[t.qa[1:4]]),other=ids[b if ids[a]=="pad" else a],
                                    normal_n=w[0],pad=t.m.geom(a if ids[a]=="pad" else b).name))
                assert hits
                contacts.extend(hits)
                h.write("stop_contacts.csv",contacts)
                if seed==2611001:
                    movies["recontact"]=write_movie("recontact",[film(t,r,row,tape)])
                continue
            if level=="fixed":
                assert row["end"]=="no_support" and not row["opened"]
                movies["no_support"]=write_movie("no_support",[film(t,r,row,tape)])
                continue
            assert row["physical"] and row["vision"]
            if mode=="B":
                full.append(film(t,r,row,tape))
                trace.extend(dict(seed=seed,**f) for f in tape.frames)
                if seed==2601000:
                    movies["demo"]=demo(t,tape,row)
            if seed==2601000:
                openings.append((mode,film(t,r,row,tape,True)))
    movies["continuous"]=write_movie("continuous",full)
    movies["release"]=write_movie("release",[video for _,video in sorted(openings)])
    h.write("replay_trace.csv",trace)
    (h.OUT/"media.json").write_text(json.dumps(movies,indent=2))


if __name__=="__main__":
    main()
