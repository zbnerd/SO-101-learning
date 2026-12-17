"""Phase 9c. Pinned SO-101 MuJoCo model and simulated camera check, Kaggle CPU only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

REV = "4684f500b94d07194f2c860314c4e27cb9349e8c"
REPO = "lerobot/so101-tabletop-mujoco"
BENCH = "470e09e2b66658049e1248378f20ce39bd134ad6"
CAL = "97b870f2757d37b37b1084822cdf218dc51c9be2864e5295d92cd8a07ebe5752"
OUT = Path("/kaggle/working")
NAMES = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
CUBES = ("red_cube","green_cube","blue_cube","yellow_cube")
CAMERAS = ("top","wrist_cam")
FPS, SUB = 30, 7
PACKAGE = "mujoco==3.3.7"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    root.mkdir(exist_ok=False)
    with requests.Session() as http:
        http.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
                   status_forcelist=(429,500,502,503,504))))
        def get(url):
            res = http.get(url,timeout=90)
            res.raise_for_status()
            return res
        src = f"https://raw.githubusercontent.com/5hadytru/so101_bench/{BENCH}/source/so101_bench/so101_bench/utils"
        path = root/"lerobot_calibration.py"
        path.write_bytes(get(src+"/lerobot_calibration.py").content)
        assert digest(path)==CAL
        tree = get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true").json()
        def fetch(entry):
            rel = entry["path"]
            dest = root/rel
            assert dest.resolve().is_relative_to(root.resolve())
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(get(f"https://huggingface.co/{REPO}/resolve/{REV}/{rel}").content)
            assert dest.stat().st_size==entry["size"],rel
            if entry.get("lfs"):
                assert digest(dest)==entry["lfs"]["oid"],rel
        selected = [e for e in tree if e["path"].endswith((".stl",".xml","/LICENSE")) or
                    e["path"]=="textures/wood.png"]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch,selected))
    subprocess.run([sys.executable,"-m","pip","download","-q","--only-binary=:all:","--no-deps",
                    "-d",str(root/"wheels"),PACKAGE,"glfw==2.10.0","PyOpenGL==3.1.10","etils","absl-py"],
                   check=True)
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def runtime(root):
    import ctypes.util
    os.environ["MUJOCO_GL"] = "osmesa" if ctypes.util.find_library("OSMesa") else "egl"
    os.environ["PYOPENGL_PLATFORM"] = os.environ["MUJOCO_GL"]
    os.environ["EGL_PLATFORM"] = "surfaceless"
    target = Path("/kaggle/temp/so101_mj")
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--target",str(target),
                    "-q",*map(str,(root/"wheels").glob("*.whl"))],check=True)
    sys.path[:0] = [str(root),str(target)]
    assert digest(root/"lerobot_calibration.py")==CAL
    import lerobot_calibration as cal
    import mujoco as mj
    assert tuple(cal.LEROBOT_JOINT_ORDER)==NAMES and mj.__version__=="3.3.7"
    return mj,cal


def build(mj,root,table):
    arm = root/"robotstudio_so101/so101.xml"
    if table:
        scene = mj.MjSpec.from_file(str(root/"so101_tabletop.xml"))
        robot = mj.MjSpec.from_file(str(arm))
        for key in ("timestep","integrator","cone","iterations","ls_iterations","impratio"):
            setattr(scene.option,key,getattr(robot.option,key))
        for mat in robot.materials:
            if not mat.name.startswith("sts3215"):
                mat.rgba = [.30,.62,.68,1.]
        scene.attach(robot,site=scene.site("so101_mount"),prefix="")
        m = scene.compile()
    else:
        m = mj.MjModel.from_xml_path(str(arm))
    m.opt.timestep = 1/(FPS*SUB)
    assert m.nu==6
    return m


def indices(mj,m):
    j = np.array([m.joint(n).id for n in NAMES])
    u = np.array([m.actuator(n).id for n in NAMES])
    ids = m.jnt_qposadr[j]
    assert np.all(m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE)
    assert np.array_equal(m.actuator_trnid[u,0],j)
    assert np.all(m.actuator_gear[u,0]>0) and np.all(m.actuator_ctrllimited[u])
    lo = np.maximum(m.jnt_range[j,0],m.actuator_ctrlrange[u,0])
    hi = np.minimum(m.jnt_range[j,1],m.actuator_ctrlrange[u,1])
    assert len(set(ids))==6 and np.all(hi>lo)
    return ids,u,lo,hi


def reset_scene(mj,m,d,qpos,xy):
    mj.mj_resetData(m,d)
    qa,ua,lo,hi = indices(mj,m)
    d.ctrl[ua] = d.qpos[qa] = np.clip(qpos,lo,hi)
    assert np.shape(xy)==(4,2)
    for name,pos in zip(CUBES,xy,strict=True):
        i = m.jnt_qposadr[m.body(name).jntadr[0]]
        d.qpos[i:i+2] = pos
    mj.mj_forward(m,d)


def main():
    start = perf_counter()
    root = OUT/"sim_assets"
    files = prepare(root)
    print("Pinned scene, meshes and wheels",len(files),flush=True)
    mj,cal = runtime(root)
    bare = build(mj,root,False)
    qa,ua,lo,hi = indices(mj,bare)
    # Central poses and equal opposite target perturbations isolate the simulated signs.
    home = (lo+hi)/2
    signs = []
    for k in range(6):
        pair = []
        for direction in (-1,1):
            d = mj.MjData(bare)
            d.qpos[qa] = home
            d.ctrl[ua] = home
            d.ctrl[ua[k]] += direction*.05
            mj.mj_step(bare,d,nstep=SUB*4)
            pair.append(float(d.qpos[qa[k]]))
        signs.append(pair[1]-pair[0])
    assert min(signs)>0
    m = build(mj,root,True)
    d = mj.MjData(m)
    init = np.deg2rad([0,-60,60,35,0,23])
    reset_scene(mj,m,d,init,[(.19,-.10),(.27,-.10),(.19,0),(.27,0)])
    mj.mj_step(m,d,nstep=SUB*30)
    mj.mj_forward(m,d)
    assert abs(d.time-1)<1e-9 and np.isfinite(d.qpos).all()
    views = {}
    with mj.Renderer(m,height=96,width=128) as render:
        for name in CAMERAS:
            render.update_scene(d,camera=name)
            im = render.render()
            assert im.shape==(96,128,3) and np.ptp(im)>0
            views[name] = dict(shape=list(im.shape),sd=float(im.std()),fovy=float(m.cam_fovy[m.camera(name).id]),
                               parent=m.body(m.cam_bodyid[m.camera(name).id]).name)
    assert m.cam_bodyid[m.camera("top").id]==0 and m.cam_bodyid[m.camera("wrist_cam").id]!=0
    audit = dict(source_sha256=digest(Path(__file__)),revision=REV,benchmark=BENCH,files=files,
                 python=sys.version.split()[0],numpy=np.__version__,mujoco=mj.__version__,backend=os.environ["MUJOCO_GL"],
                 names=NAMES,lower=lo.tolist(),upper=hi.tolist(),positive_minus_negative_rad=signs,
                 cameras=views,timestep=m.opt.timestep,substeps=SUB,clock_s=d.time,seconds=perf_counter()-start)
    (OUT/"scene_check.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in audit.items() if k!="files"},flush=True)


if __name__=="__main__":
    main()
