"""Kaggle CPU. Validate archived MCAPs and export synchronized camera videos and plots."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import phase09_csv

INPUT,OUT = Path("/kaggle/input"),Path("/kaggle/working")
KINDS = ("bc","diffusion","hybrid","act")
LABELS = ("Shoulder pan","Shoulder lift","Elbow flex","Wrist flex","Wrist roll","Gripper")
COLORS = ("#1864a2","#aa4f0f","#068875","#764489")
N = 1440


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def install():
    info, = INPUT.rglob("bag_wheels.json")
    assert sha(info)=="5b10daed3ab6dd78e856b27008b11e22ad8611ac20be005d1f0b679324b88e18"
    wheels = []
    for file,h in json.loads(info.read_text()).items():
        wheel = info.with_name("bag_wheels")/file
        assert sha(wheel)==h
        wheels.append(str(wheel))
    dest = Path("/kaggle/temp/ros_report")
    subprocess.run([sys.executable,"-m","pip","install","-q","--no-index","--no-deps",
                    "--target",str(dest),*wheels],check=True)
    sys.path.insert(0,str(dest))
    import phase09_rosbag
    return phase09_rosbag


def videos(ros,root,kind,row):
    # Only unpack the two known files. Read the original PNG topics, never re-render.
    seed = row["seed"]
    name = f"{kind}_seed_{seed}"
    source = root/row["archive"]
    assert sha(source)==row["archive_sha256"]
    with TemporaryDirectory(dir="/kaggle/temp") as work:
        folder = Path(work)/kind/f"seed_{seed}"
        with ZipFile(source) as z:
            for file in (name+".mcap","metadata.yaml"):
                z.extract(f"{kind}/seed_{seed}/{file}",work)
        assert sha(folder/(name+".mcap"))==row["mcap_sha256"]
        with ros.Reader(folder) as reader:
            assert phase09_csv.export(ros,reader,folder,OUT/(name+"_csv.zip")) == N
        with ros.Reader(folder) as reader, ZipFile(OUT/(name+"_video.zip"),"w") as output:
            for cam in ("top","wrist"):
                topic = ros.PREFIX+"camera/"+cam+"/image_raw/compressed"
                conn, = [c for c in reader.connections if c.topic==topic]
                dest = Path(work)/f"camera_{cam}.mp4"
                cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
                       "-s","128x96","-r","30","-i","pipe:0","-c:v","libx264","-threads","1","-preset",
                       "ultrafast","-crf","14","-pix_fmt","yuv420p",str(dest)]
                frames = 0
                with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
                    for c,t,data in reader.messages(connections=[conn]):
                        frame = ros.TYPES.deserialize_cdr(data,c.msgtype)
                        st = frame.header.stamp
                        assert t==ros.stamp(frames)==st.sec*10**9+st.nanosec
                        img = cv2.imdecode(frame.data,cv2.IMREAD_COLOR)
                        assert img.shape==(96,128,3)
                        ff.stdin.write(img.tobytes())
                        frames += 1
                    ff.stdin.close()
                    assert ff.wait()==0
                cap = cv2.VideoCapture(str(dest))
                assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==frames==N
                assert abs(cap.get(cv2.CAP_PROP_FPS)-30)<1e-6
                cap.release()
                output.write(dest,arcname=dest.name)
            output.writestr("frames.csv","frame,sim_time_s,bag_time_ns\n"+"".join(
                f"{i},{i/30:.9f},{ros.stamp(i)}\n" for i in range(N)))


def detail(kind,row,x):
    t = np.arange(N)/30
    start = row["first_clips"][1]
    fig = plt.figure(figsize=(14,12),layout="constrained")
    grid = fig.add_gridspec(4,3,height_ratios=[1,1,1.1,1.3])
    fig.suptitle(f"SO-101   /   {kind.upper()}   /   seed {row['seed']}     ·     MuJoCo at 30 Hz",fontsize=17)
    for j,n in enumerate(LABELS):
        ax = fig.add_subplot(grid[j//3,j%3])
        for a,v,c in (("ctrl","Applied","#df8432"),("q","Measured","#114778")):
            ax.plot(t,np.rad2deg(x[a][:,j]),color=c,label=v,lw=.85)
        ax.set(xlim=(0,48),title=n+"  (deg)")
        if j==0:
            ax.legend(fontsize=8,ncol=2)
    j = int(np.argmax(abs(x["before"][start]-x["ctrl"][start])))
    sl = slice(max(0,start-6),start+17)
    ax = fig.add_subplot(grid[2,0])
    for a,v,c in (("before","Requested","#b14432"),("ctrl","Applied","#df8432"),("q","Measured","#114778")):
        ax.plot(t[sl],np.rad2deg(x[a][sl,j]),".-",color=c,label=v,lw=1.2)
    ax.axvline(t[start],lw=1,ls="--",c="black")
    ax.set_title("First limit / "+LABELS[j]+" (deg)")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(grid[2,1])
    for i,name in enumerate(("Glasses","Cube","Cylinder","Brick")):
        ax.plot(t,x["distance"][:,i]*100,color=COLORS[i],label=name,lw=.9)
    ax.set_title("TCP to object center (cm)")
    ax.legend(fontsize=7,ncol=2)
    ax = fig.add_subplot(grid[2,2])
    ax.plot(t,np.rad2deg(x["q"][:,-1]),color="#8096a9",lw=.75,label="Angle (deg)")
    right = ax.twinx()
    for k,l in enumerate(("Fixed","Moving")):
        right.plot(t,x["loads"][:,k],c=COLORS[k+1],label=l+" (N)",lw=1)
    ax.set_title("Jaw angle and object contact")
    right.set_ylim(bottom=0,top=max(1.,x["loads"].max()*1.15))
    right.legend(fontsize=7,loc="upper right")
    ax.legend(fontsize=7,loc="upper left")
    ax = fig.add_subplot(grid[3,0],projection="3d")
    p = x["tcp"]*100
    ax.plot(*p.T,color="#597689",alpha=.5,lw=.6)
    ax.scatter(*p[::6].T,c=t[::6],s=3,cmap="viridis")
    ax.set(xlabel="x",ylabel="y",zlabel="z",title="TCP path (cm)")
    for i,(key,title) in enumerate((("v","Joint speed (rad/s)"),("a","Acceleration (rad/s²)"))):
        ax = fig.add_subplot(grid[3,i+1])
        for j,n in enumerate(LABELS):
            ax.plot(t,x[key][:,j],label=n,alpha=.68,lw=.65)
        ax.set_title(title)
        ax.legend(ncol=2,fontsize=7)
    for ax in fig.axes:
        if ax.name!="3d" and ax is not right:
            ax.grid(alpha=.16)
            ax.set_xlabel("Time (s)")
    fig.savefig(OUT/f"{kind}_{row['seed']}.png",dpi=105)
    plt.close(fig)


def compare(train,series):
    fig,axes = plt.subplots(3,3,figsize=(14,10),layout="constrained")
    for j,ax in enumerate(axes.flat[:6]):
        edges = np.linspace(0 if j==5 else -100,100,51)
        for name,z,c in [("Real Train",train,"#192537")]+[(k,series[k]["native"],COLORS[i]) for i,k in enumerate(KINDS)]:
            ax.hist(z[:,j],bins=edges,density=True,histtype="step",lw=1.5,color=c,label=name)
        ax.set(title=LABELS[j],xlabel="LeRobot position",ylabel="Density")
        if not j:
            ax.legend(fontsize=8)
    for ax,key,title in zip(axes[2],("v","a","loads"),("Speed |rad/s|","Acceleration |rad/s²|","Object normal load (N)")):
        for kind,c in zip(KINDS,COLORS,strict=True):
            z = np.sort(np.abs(series[kind][key]).ravel())
            ax.plot(z,100*(len(z)-np.arange(len(z)))/len(z),label=kind,color=c)
        ax.set(title=title,yscale="log",ylabel="Samples at least this large (%)",xlabel="Magnitude")
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.suptitle("Real Train vs. reconstructed MuJoCo states   /   5 layouts per policy",fontsize=16)
    fig.savefig(OUT/"distributions.png",dpi=125)
    plt.close(fig)


def main():
    start = perf_counter()
    ros = install()
    cv2.setNumThreads(1)
    data, = INPUT.rglob("full_video.json")
    assert sha(data)=="b966a2d04c2b51f7f6090f9ed7ec08d6803d8bc1050597099b4f7db92ac3393f"
    rows = data.with_name("rows.npz")
    assert sha(rows)==json.loads(data.read_text())["files"]["rows.npz"]
    with np.load(rows,allow_pickle=False) as f:
        train = f["q"][f["train"]]
    assert train.shape==(23289,6)
    stats,series = {},{}
    for kind in KINDS:
        path, = INPUT.rglob(kind+"_telemetry.json")
        info = json.loads(path.read_text())
        assert info["writer_sha256"]==sha(Path(ros.__file__))
        all_rows = []
        for row in info["episodes"]:
            assert row["mismatched_commands"]==0 and row["clipped_frames"]==row["original_clipped"]
            with np.load(path.with_name(f"{kind}_seed_{row['seed']}_metrics.npz"),allow_pickle=False) as z:
                x = dict(z)
            assert x["q"].shape==(N,6) and all(np.isfinite(v).all() for v in x.values())
            detail(kind,row,x)
            videos(ros,path.parent,kind,row)
            print(kind,row["seed"],perf_counter()-start,flush=True)
            all_rows.append(x)
        series[kind] = {k:np.concatenate([x[k] for x in all_rows]) for k in ("native","v","a","loads")}
        z = series[kind]
        stats[kind] = dict(source=sha(path),frames=len(z["v"]),
                           abs_velocity_p95=np.percentile(abs(z["v"]),95,axis=0).tolist(),
                           abs_acceleration_p95=np.percentile(abs(z["a"]),95,axis=0).tolist(),
                           max_normal_N=z["loads"].max(0).tolist(),
                           bilateral_load_frames=int((z["loads"]>0).all(1).sum()),
                           csv_sha256={p.name:sha(p) for p in OUT.glob(kind+"_seed_*_csv.zip")},
                           video_sha256={p.name:sha(p) for p in OUT.glob(kind+"_seed_*_video.zip")})
    compare(train,series)
    graph = {p.name:sha(p) for p in OUT.glob("*.png")}
    assert len(graph)==21
    result = dict(policies=stats,graph_sha256=graph,elapsed_s=perf_counter()-start,source=sha(Path(__file__)),
                  csv_source=sha(Path(phase09_csv.__file__)),
                  opencv=cv2.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__)
    (OUT/"analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
