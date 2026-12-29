"""SO-101 SmolVLA | 15개 시나리오를 이어 보는 MuJoCo 뷰어 (Windows / VS Code).

Run Python File로 실행합니다. 기존 평가 폴더에서 배치와 시드, 지시를 읽습니다.
기존 GIF에는 3D 상태가 없어 첫 실행 시 같은 정책으로 다시 생성하고 궤적을 저장합니다.
다음부터는 캐시를 읽습니다. 원본 평가 폴더와 가중치를 수정하지 않습니다.
원래 평가와 동일한 20 Hz, 세 지시문 동시 추론, 동일한 노이즈를 사용합니다.
재생 배속은 화면의 시간만 바꿉니다. 로봇에 명령을 보내지 않습니다.

Space 재생/일시정지    Up/Down 또는 +/- 배속    1 정속    P/N 이전/다음    R 처음부터
Left/Right 50 ms 이동    ,/. 2 ms 이동    F 첫 충돌    J 그래프 관절 변경
C 카메라    마우스 왼쪽 회전, 오른쪽 이동, 휠 확대    하단 시간 막대 클릭으로 이동
L 전체 반복    Home 전체 처음    Esc 종료

--speed 0.5 --start 7 --paused    7번 시나리오부터 0.5배속으로 준비
--refresh                          궤적 새로 생성
--check                            모델 추론 없이 화면과 조작 진단
--run 경로                         다른 5배치 3지시 결과 폴더 지정

Scene parameters follow ady95/physicalai_tutorial (f4bd703ee0be5db3a2929b041ef97e67721ee922).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from functools import lru_cache
import time
import hashlib
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np
from tqdm.auto import tqdm
import glfw
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

HOME = Path.home()
ROOT = HOME / "SO-101-learning"
DEFAULT_MODEL = ROOT / "research" / "smolvla" / "pretrained_model"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", HOME / ".cache/huggingface")) / "hub"))
MULTI = "caspar/so101_multicolor_sim"
COLORS = ("red", "green", "yellow")
PROMPTS = {c: f"Pick up the {c} cube and put it in the blue box." for c in COLORS}
JOINTS = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
STATE, ACTION = "observation.state", "action"
TOP, WRIST = "observation.images.top", "observation.images.wrist"
FPS = 20
SWATCH = {"red":"#ff736c", "green":"#44d593", "yellow":"#ffdc5c"}


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save_json(p, value):
    temp = p.with_suffix(".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(p)


def save_csv(p, rows):
    if not rows:
        return
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def need(test, msg):
    if not test:
        raise ValueError(msg)


@dataclass(frozen=True)
class Label:
    key: str
    text: str
    index: int


def task_labels(requested):
    # Exact metadata from the three prompts used in this evaluation.
    labels = [Label(c, PROMPTS[c], i) for i,c in enumerate(COLORS)]
    if not requested:
        return labels
    selected = []
    for text in requested:
        match = [lab for lab in labels if text.casefold() in
                 (lab.key, str(lab.index), lab.text.casefold())]
        need(len(match)==1, f"알 수 없는 지시문 {text!r}")
        if match[0] not in selected:
            selected.append(match[0])
    return selected


def local_snapshot(repo, required):
    root = HUB / ("models--" + repo.replace("/", "--"))
    ref = root / "refs/main"
    paths = []
    if ref.is_file():
        paths.append(root / "snapshots" / ref.read_text().strip())
    paths += sorted((root / "snapshots").glob("*"))
    return next((d for d in paths if all((d/f).is_file() for f in required)), None)


def processors(path, device):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.factory import make_pre_post_processors
    cfg = SmolVLAConfig.from_pretrained(str(path), local_files_only=True)
    cfg.device = device
    pre,post = make_pre_post_processors(cfg, pretrained_path=str(path),
        preprocessor_overrides={"device_processor":{"device":device}})
    return cfg,pre,post


class Policy:
    """The only model inputs are two RGB views, six measured joint angles and a task string."""
    def __init__(self,path,check=False):
        import torch
        self.torch = torch
        if not check:
            need(torch.cuda.is_available(), f"CUDA 사용 불가. Python 경로 {sys.executable}")
            print("GPU", torch.cuda.get_device_name(0),flush=True)
        self.device = "cpu" if check else "cuda"
        self.cfg, self.pre, self.post = processors(path,self.device)
        self.chunk = self.cfg.chunk_size
        need(self.cfg.n_obs_steps == 1 and self.cfg.output_features[ACTION].shape[0] == 6, "모델 구성 불일치")
        from safetensors import safe_open
        self.stats = {}
        for file in path.glob("policy_preprocessor*.safetensors"):
            with safe_open(str(file), framework="np") as f:
                for k in f.keys():
                    if k in [f"{key}.{a}" for key in (STATE,ACTION) for a in ("mean","std")]:
                        self.stats[k] = np.array(f.get_tensor(k), dtype=np.float32).reshape(6)
        need(len(self.stats)==4,"저장된 정규화 통계가 없습니다.")
        if check:
            return
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        cached = local_snapshot(self.cfg.vlm_model_name, ["config.json","tokenizer.json","model.safetensors"])
        if cached:
            self.cfg.vlm_model_name = str(cached)
        print("저장 모델 로딩",path,flush=True)
        self.net = SmolVLAPolicy.from_pretrained(str(path), config=self.cfg,
                       local_files_only=True, strict=True).float().to("cuda").eval()

    def encode(self,states,top,wrist,texts):
        t = self.torch
        def rgb(x):
            a = t.as_tensor(x)
            if a.ndim == 4 and a.shape[-1] == 3:
                a = a.permute(0,3,1,2)
            need(a.ndim==4 and a.shape[1]==3,"RGB 입력 차원 오류")
            return a.contiguous().float()/255.0 if a.dtype==t.uint8 else a.contiguous().float()
        batch = {STATE:t.as_tensor(states,dtype=t.float32), TOP:rgb(top), WRIST:rgb(wrist),
                 "task":list(texts)}
        b = self.pre(batch)
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
        need(all(f"observation.images.camera{i}" in b for i in (1,2)), "카메라 키 연결 실패")
        tokens=b[OBS_LANGUAGE_TOKENS]
        need(len(t.unique(tokens, dim=0)) == len(set(texts)), "서로 다른 지시문이 같은 토큰이 됐습니다.")
        return b

    def predict(self,b,seed):
        t = self.torch
        rng = t.Generator(device="cpu").manual_seed(seed)
        noise = t.randn((1,self.chunk,self.cfg.max_action_dim), generator=rng)
        noise = noise.repeat(len(b[STATE]),1,1).to(self.device)
        with t.inference_mode():
            self.net.reset()
            z = self.net.predict_action_chunk(b, noise=noise)
            pred = self.post(z)
            out = pred.detach().float().cpu().numpy()
        need(out.shape==(len(b[STATE]),self.chunk,6) and np.isfinite(out).all(), "행동 크기/유한성 검사 실패")
        return out


def robot_path(user_path=None):
    if user_path:
        path=Path(user_path)
        return path if path.is_file() else path/"so101.xml"
    sub = "robotstudio_so101/so101.xml"
    snap = local_snapshot("lerobot/so101-tabletop-mujoco", [sub])
    if snap is None:
        from huggingface_hub import snapshot_download
        snap=Path(snapshot_download("lerobot/so101-tabletop-mujoco",
                  revision="4684f500b94d07194f2c860314c4e27cb9349e8c",
                  allow_patterns=["robotstudio_so101/*"]))
    return snap / sub


def build_world(path):
    """Construct the Multicolor test scene from the cached SO-101 model. No files modified."""
    import mujoco as mj
    node=ET.parse(path).getroot()
    node.find("compiler").set("meshdir", str(path.parent/"assets"))
    node.find("option").set("timestep","0.002")
    vis=node.find("visual")
    ET.SubElement(vis,"global",offwidth="640",offheight="480")
    ET.SubElement(vis,"headlight",ambient=".3 .3 .3",diffuse=".6 .6 .6",specular="0 0 0")
    assets=node.find("asset")
    ET.SubElement(assets,"texture",type="2d",name="tiles",builtin="checker",mark="edge",
                  rgb1=".85 .85 .85",rgb2=".75 .75 .75",markrgb=".6 .6 .6",width="300",height="300")
    ET.SubElement(assets,"material",name="tiles",texture="tiles",texuniform="true",
                  texrepeat="8 8",reflectance=".1")
    w=node.find("worldbody")
    ET.SubElement(w,"light",pos="0 0 1.5",dir="0 0 -1",directional="true",diffuse=".6 .6 .6")
    ET.SubElement(w,"geom",name="table",type="plane",size="1 1 .05",material="tiles",rgba="1 1 1 1")
    ET.SubElement(w,"camera",name="top",pos=".2 0 .8",quat="1 0 0 0")
    for j,(c,rgba) in enumerate(zip(COLORS,(".9 .1 .1 1",".1 .7 .2 1",".95 .85 .1 1"))):
        b=ET.SubElement(w,"body",name=c,pos=f".21 {(j-1)*.1} .015")
        ET.SubElement(b,"freejoint",name=f"free_{c}")
        ET.SubElement(b,"geom",name=f"block_{c}",type="box",size=".015 .015 .015",
                      rgba=rgba,mass=".02",friction="1.5 .005 .0001",condim="4")
    box=ET.SubElement(w,"body",name="blue_bin",pos=".05 .22 0")
    for i,(pos,size) in enumerate([("0 0 .003",".05 .05 .003"),
            ("0 .05 .015",".05 .003 .015"),("0 -.05 .015",".05 .003 .015"),
            (".05 0 .015",".003 .05 .015"),("-.05 0 .015",".003 .05 .015")]):
        ET.SubElement(box,"geom",name=f"bin_{i}",pos=pos,size=size,type="box",rgba=".2 .4 .9 1")
    m=mj.MjModel.from_xml_string(ET.tostring(node,encoding="unicode"))
    need(m.nu==6 and all(m.joint(i).name==m.actuator(i).name==n for i,n in enumerate(JOINTS)),
         "로봇 관절 순서가 예상과 다릅니다.")
    return m


def sample_layout(rng):
    points=[]
    for _ in range(2000):
        r, theta=rng.uniform(.17,.27), rng.uniform(-.7,.7)
        xy=r*np.array([np.cos(theta),np.sin(theta)])
        if all(np.linalg.norm(p-xy)>.07 for p in points):
            points.append(xy)
        if len(points)==3:
            return np.stack(points)
    raise RuntimeError("배치를 생성하지 못했습니다.")


def reset_world(m,layout):
    import mujoco as mj
    d=mj.MjData(m)
    d.qpos[:6]=d.ctrl[:6]=[0,-1.5,.5,0,0,0]
    for color,xy in zip(COLORS,layout):
        d.joint("free_"+color).qpos[:]=[*xy,.015,1,0,0,0]
    mj.mj_forward(m,d)
    return d


def image(renderer,d,camera):
    renderer.update_scene(d, camera=camera)
    return renderer.render().copy()


class Contacts:
    """All geometric identities come from the simulated scene, never from policy inputs."""
    def __init__(self, m, label, layout):
        self.label, self.layout = label, layout
        self.kind, self.name = [], []
        for i in range(m.ngeom):
            geom = m.geom(i)
            body = m.body(int(m.geom_bodyid[i])).name
            name = geom.name or f"{body}#{i}"
            if name == "table":
                kind = "table"
            elif name == "bin_0":
                kind = "floor"
            elif body == "blue_bin":
                kind = "wall"
            elif body in COLORS:
                kind = body
            elif (name.startswith(("moving_jaw_", "fixed_jaw_")) or
                  (body in ("gripper", "moving_jaw_so101_v1") and m.geom_group[i] == 4)):
                kind = "jaw"
            else:
                kind = "robot"
            self.name.append(name)
            self.kind.append(kind)
        self.events = []
        self.active = {}
        self.on_floor, self.in_contact_with_robot = set(), set()

    def classify(self, a, b):
        # Support and commanded jaw contact are allowed. No force or time cutoffs.
        robot = {"robot", "jaw"}
        if a in robot or b in robot:
            if b in robot:
                a,b = b,a
            if b in robot:
                return "self"
            if b == self.label.key:
                return None if a == "jaw" else "arm_target"
            if b in COLORS:
                return "robot_other_cube"
            return "robot_table" if b == "table" else "robot_bin"
        if a not in COLORS:
            a,b = b,a
        if a not in COLORS or b == "table":
            return None
        if b in COLORS:
            return "cube_cube"
        if b == "wall":
            return "cube_wall"
        if b == "floor" and a != self.label.key:
            return "other_cube_in_bin"
        return None

    def observe(self, d, t):
        # mj_step exposes the contacts used to integrate the step that began at t.
        # Repeated solver points for a geometry pair form one continuous event.
        now = {}
        self.on_floor.clear()
        self.in_contact_with_robot.clear()
        for con in d.contact:
            if con.efc_address < 0 or con.dist > 0:
                continue
            i,j = sorted((int(con.geom1), int(con.geom2)))
            a,b = self.kind[i], self.kind[j]
            if a in COLORS or b in COLORS:
                color, other = (a,b) if a in COLORS else (b,a)
                if other == "floor":
                    self.on_floor.add(color)
                if other in ("jaw", "robot"):
                    self.in_contact_with_robot.add(color)
            reason = self.classify(a,b)
            key = (i,j)
            if not reason or key in now:
                continue
            if key in self.active:
                event = self.active[key]
                event["last_seen_s"] = round(t, 6)
            else:
                event = dict(layout=self.layout, requested=self.label.key,
                             start_s=round(t,6), last_seen_s=round(t,6),
                             collision=reason, geom_a=self.name[i], geom_b=self.name[j])
                self.events.append(event)
            now[key] = event
        self.active = now

    def released(self):
        return [c for c in COLORS if c in self.on_floor and c not in self.in_contact_with_robot]

    def report(self, d, gif, stride, seed):
        colors = self.released()
        placed = self.label.key in colors
        first = self.events[0] if self.events else None
        xyz = {c:d.body(c).xpos.round(6).tolist() for c in COLORS}
        x,y,z = xyz[self.label.key]
        outcome = "multiple" if len(colors)>1 else (colors[0] if colors else "none")
        return dict(layout=self.layout, task_index=self.label.index, task=self.label.text,
                    requested=self.label.key, final_bin_colors="+".join(colors) or "none",
                    target_placed=int(placed), collision=int(bool(first)),
                    success=int(placed and not first), first_collision_s=first["start_s"] if first else "",
                    first_collision=first["collision"] if first else "",
                    contact_events=len(self.events), target_x_m=x, target_y_m=y, target_z_m=z,
                    all_final_xyz_m=json.dumps(xyz), outcome=outcome, gif=gif, stride=stride, noise_seed=seed)


DURATION = 12
N = 15
TICKS = DURATION*FPS
SPEEDS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0, 8.0)
DEFAULT_RUN = ROOT/"outputs"/"smolvla_task_eval"/"place_20261228_235853_472265"
CACHE_BASE = ROOT/"outputs"/"smolvla_3d_replays"


def load_plan(run):
    info = read_json(run/"run.json")
    layouts = read_json(run/"layouts.json")
    with (run/"trials.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    need(len(layouts)==5 and len(rows)==N, "배치 5개와 시나리오 15개가 필요합니다.")
    need(info["source"]==MULTI, "Multicolor 평가 결과가 필요합니다.")
    labels = [Label(t["key"],t["text"],int(t["index"])) for t in info["tasks"]]
    need(tuple(x.key for x in labels)==COLORS, "기존 평가의 빨강, 초록, 노랑 순서를 확인하세요.")
    for i,r in enumerate(rows):
        lab=labels[i%3]
        need(int(r["layout"])==i//3+1 and r["requested"]==lab.key and r["task"]==lab.text,
             "시나리오 순서 또는 지시문 불일치")
    xyz = np.asarray([[layout[k] for k in COLORS] for layout in layouts], dtype=float)
    need(xyz.shape==(5,3,2) and np.isfinite(xyz).all(), "배치 좌표 오류")
    return info, xyz, rows, labels


def cache_folder(run, model, xml, dest):
    # Fingerprint only local inputs that affect replay. Playback rate is not part of the key.
    key=hashlib.sha256(b"SO101-recording-v1")
    for p in [run/"run.json", run/"trials.csv", run/"layouts.json", xml, Path(__file__)]:
        key.update(p.read_bytes())
    key.update(str(model.resolve()).encode())
    for p in sorted(model.rglob("*")):
        if p.suffix in (".safetensors",".json"):
            st=p.stat()
            key.update(f"{p.relative_to(model)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return dest/(run.name+"_"+key.hexdigest()[:12])


def regenerate(m, policy, plan, out):
    info, layouts, source, labels = plan
    stride=int(source[0]["stride"])
    need(1<=stride<=policy.chunk and all(int(r["stride"])==stride for r in source),
         "행동 실행 간격이 다릅니다.")
    dt=m.opt.timestep
    steps=round(1/(dt*FPS))
    need(np.isclose(steps*dt,1/FPS),"제어 주기 불일치")
    pos=np.empty((N,TICKS*steps+1,m.nq),np.float64)
    raw=np.empty((N,TICKS,6),np.float32)
    ctrl=np.empty_like(raw)
    rows,events=[],[]
    names=[lab.text for lab in labels]
    with mj.Renderer(m,height=240,width=320) as renderer, tqdm(
            total=TICKS*5,desc="MuJoCo 3D 궤적 생성",unit="tick") as bar:
        for layout_idx,layout in enumerate(layouts):
            start=layout_idx*3
            bar.set_postfix_str(f"{start+1:02d} - {start+3:02d} / 15")
            seed=int(source[start]["noise_seed"])
            need(all(int(r["noise_seed"])==seed for r in source[start:start+3]),"시드 불일치")
            ds=[reset_world(m,layout) for lab in labels]
            audits=[Contacts(m,lab,layout_idx+1) for lab in labels]
            for j,d in enumerate(ds):
                pos[start+j,0]=d.qpos
            for k in range(TICKS):
                if k%stride==0:
                    frames=np.stack([image(renderer,d,"top") for d in ds])
                    wrists=np.stack([image(renderer,d,"wrist_cam") for d in ds])
                    states=np.stack([d.qpos[:6].copy() for d in ds])
                    b=policy.encode(states,frames,wrists,names)
                    actions=policy.predict(b,seed+k)
                for j,(d,audit) in enumerate(zip(ds,audits)):
                    idx=start+j
                    raw[idx,k]=actions[j,k%stride]
                    d.ctrl[:]=np.clip(raw[idx,k],m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
                    ctrl[idx,k]=d.ctrl
                    for h in range(steps):
                        t=d.time
                        mj.mj_step(m,d)
                        audit.observe(d,t)
                        pos[idx,1+k*steps+h]=d.qpos
                    mj.mj_forward(m,d)
                    need(np.isfinite(d.qpos).all() and np.isclose(d.time,(k+1)/FPS),
                         "MuJoCo 상태 오류")
                    if k==TICKS-1:
                        audit.observe(d,d.time)
                bar.update()
            for j,(d,audit) in enumerate(zip(ds,audits)):
                ref=source[start+j]
                r=audit.report(d,"",stride,seed)
                r["scenario"]=start+j+1
                r["matches_previous_outcome"]=all(str(r[k])==ref[k] for k in
                    ("target_placed","collision","success","outcome"))
                r["matches_previous_final_xyz"]=json.loads(r["all_final_xyz_m"])==json.loads(ref["all_final_xyz_m"])
                if audit.events:
                    r["first_pair"]=audit.events[0]["geom_a"]+" / "+audit.events[0]["geom_b"]
                else:
                    r["first_pair"]=""
                rows.append(r)
                events.extend(audit.events)
    save_csv(out/"replay_trials.csv", rows)
    if events:
        save_csv(out/"replay_contacts.csv",events)
    # Each target is issued at t. Measured state is sampled at t and t + 0.05 s.
    with (out/"joint_trace.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scenario","layout","color","time_s","new_chunk"]+
                   [prefix+"_"+n for prefix in ("raw","ctrl","q_before","q_after") for n in JOINTS])
        for i,row in enumerate(rows):
            for k in range(TICKS):
                vals=np.r_[raw[i,k],ctrl[i,k],pos[i,k*steps,:6],pos[i,(k+1)*steps,:6]]
                w.writerow([i+1,row["layout"],row["requested"],k/FPS,int(k%stride==0),*vals.round(7)])
    partial=out/"trace.part"
    with partial.open("wb") as f:
        np.savez(f,q=pos,ctrl=ctrl,rows=np.array(json.dumps(rows,ensure_ascii=False)),dt=np.array(dt))
    partial.replace(out/"trace.npz")


def load_trace(m, out):
    with np.load(out/"trace.npz",allow_pickle=False) as z:
        q,ctrl,rows,dt=z["q"],z["ctrl"],json.loads(z["rows"].item()),float(z["dt"])
    need(len(rows)==N and dt==m.opt.timestep and q.shape==(N,round(DURATION/dt)+1,m.nq)
         and ctrl.shape==(N,TICKS,6) and np.isfinite(q).all() and np.isfinite(ctrl).all(),
         "캐시 형식이 다릅니다. --refresh 옵션으로 다시 만드세요.")
    print("이전 실행과 비교한 안착 및 충돌 결과 일치",sum(r["matches_previous_outcome"] for r in rows),"/ 15")
    print("이전 실행과 비교한 최종 큐브 좌표 일치",sum(r["matches_previous_final_xyz"] for r in rows),"/ 15")
    return q,ctrl,rows


class Timeline:
    def __init__(self,args,rows):
        self.rows=rows
        self.i=args.start-1
        self.t=0.0
        self.play=not args.paused
        self.loop=args.loop
        self.rate=SPEEDS.index(args.speed)
        self.camera=0
        self.joint=0
        self.drag=None

    def advance(self,elapsed):
        if not self.play:
            return
        self.t+=elapsed*SPEEDS[self.rate]
        while self.t>=DURATION:
            if self.i==N-1 and not self.loop:
                self.t=DURATION
                self.play=False
                return
            self.i=(self.i+1)%N
            self.t-=DURATION

    def handle(self,key):
        if key==glfw.KEY_SPACE:
            if self.t>=DURATION and self.i==N-1:
                self.t=0
                self.i=0
            self.play=not self.play
        elif key in (glfw.KEY_EQUAL,glfw.KEY_UP,glfw.KEY_KP_ADD):
            self.rate=min(self.rate+1,len(SPEEDS)-1)
        elif key in (glfw.KEY_MINUS,glfw.KEY_DOWN,glfw.KEY_KP_SUBTRACT):
            self.rate=max(0,self.rate-1)
        elif key in (glfw.KEY_1,glfw.KEY_KP_1):
            self.rate=SPEEDS.index(1.)
        elif key in (glfw.KEY_N,glfw.KEY_P):
            self.i=(self.i+(1 if key==glfw.KEY_N else -1))%N
            self.t=0.
        elif key in (glfw.KEY_HOME,glfw.KEY_R):
            if key==glfw.KEY_HOME:
                self.i=0
            self.t=0.
        elif key in (glfw.KEY_LEFT,glfw.KEY_RIGHT,glfw.KEY_PERIOD,glfw.KEY_COMMA):
            self.play=False
            delta={glfw.KEY_LEFT:-.05,glfw.KEY_RIGHT:.05,glfw.KEY_COMMA:-.002,glfw.KEY_PERIOD:.002}
            self.t=round(max(0.,min(DURATION,self.t+delta[key])),6)
        elif key==glfw.KEY_F:
            hit=self.rows[self.i]["first_collision_s"]
            if hit!="":
                self.t=float(hit)
                self.play=False
        elif key==glfw.KEY_C:
            self.camera=(self.camera+1)%3
        elif key==glfw.KEY_J:
            self.joint=(self.joint+1)%6
        elif key==glfw.KEY_L:
            self.loop=not self.loop


BG="#0e1928"
FG="#eef5ff"
SOFT="#a1b3ca"
MINT="#5fe0c6"
GOLD="#ffc45e"
EDGE="#314560"
HIT="#ff947a"


@lru_cache(None)
def ui_font(size, style="en"):
    folder=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    file={"en":"segoeuib.ttf","mono":"consola.ttf","kr":"malgun.ttf","kb":"malgunbd.ttf"}[style]
    try:
        return ImageFont.truetype(str(folder/file),size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(draw,x,y,text,px=16,style="en",color=FG,anchor="lm"):
    draw.text((x,y),str(text),fill=color,font=ui_font(px,style),anchor=anchor)


def paint(picture,left,bottom,context):
    width,height=picture.size
    data=np.ascontiguousarray(np.asarray(picture)[::-1]).ravel()
    mj.mjr_drawPixels(data,None,mj.MjrRect(left,bottom,width,height),context)


def header(w,h,t):
    im=Image.new("RGB",(w,h),BG)
    d=ImageDraw.Draw(im)
    r=t.rows[t.i]
    col=SWATCH[r["requested"]]
    label(d,20,29,"SO-101",22)
    label(d,122,30,f"{t.i+1:02d} / 15     LAYOUT {r['layout']:02d}",17,"mono",SOFT)
    d.ellipse((344,22,358,36),fill=col)
    label(d,373,29,r["task"],17 if w>=1140 else 15)
    status="PLAY" if t.play else "PAUSE"
    label(d,w-20,29,f"{status}   {SPEEDS[t.rate]:g}x",20,"mono",MINT if t.play else GOLD,"rm")
    return im


def footer(w,h,t):
    im=Image.new("RGB",(w,h),BG)
    d=ImageDraw.Draw(im)
    col=SWATCH[t.rows[t.i]["requested"]]
    label(d,20,19,f"{t.t:06.3f} / 12.000 s",16,"mono")
    label(d,w//2,19,["ORBIT","TOP","WRIST"][t.camera]+"      "+("REPEAT" if t.loop else "ONCE"),
          14,"mono",SOFT,"mm")
    label(d,w-20,19,f"{t.i*12+t.t:06.2f} / 180.00 s",16,"mono",FG,"rm")
    d.rounded_rectangle((20,37,w-20,45),4,fill=EDGE)
    x=20+int((w-40)*t.t/DURATION)
    if x>20:
        d.rectangle((20,37,x,45),fill=col)
    hit=t.rows[t.i]["first_collision_s"]
    if hit!="":
        p=20+int((w-40)*float(hit)/DURATION)
        d.rectangle((p-2,33,p+2,49),fill=HIT)
    d.ellipse((x-6,35,x+6,47),fill=FG)
    for i in range(N):
        x0=20+int(i*(w-40)/N)
        x1=20+int((i+1)*(w-40)/N)-4
        shade=SWATCH[t.rows[i]["requested"]]
        d.rounded_rectangle((x0,58,x1,84),5,fill=shade if i==t.i else "#203149")
        label(d,(x0+x1)//2,71,f"{i+1:02d}",15,"mono",BG if i==t.i else shade,"mm")
    label(d,w//2,106,"Space 재생/정지     ↑ ↓ 배속     1 정속     ← → 50ms     P/N 이전/다음     R 다시     C 시점     F 첫 충돌     J 관절     L 반복",
          15 if w>1110 else 13,"kr",SOFT,"mm")
    return im


def side(w,h,t,q,ctrl,frame,k):
    r=t.rows[t.i]
    im=Image.new("RGB",(w,h),"#162438")
    d=ImageDraw.Draw(im)
    hit=r["first_collision_s"]
    collision=hit!="" and t.t>=float(hit)
    label(d,20,25,"FIRST CONTACT",14,"mono",SOFT)
    label(d,w-20,25,"NONE" if hit=="" else f"{float(hit):.3f} s",17,"mono",HIT if collision else SOFT,"rm")
    label(d,20,55,r["first_collision"] or "No collision",18,"en",HIT if hit!="" else MINT)
    label(d,20,80,r["first_pair"] or "No unexpected contact",14,"mono",SOFT)
    d.line((20,103,w-20,103),fill=EDGE)
    label(d,20,127,"최종 안착",16,"kr",SOFT)
    label(d,113,127,"성공" if r["target_placed"] else "실패",16,"kb",MINT if r["target_placed"] else HIT)
    label(d,w-20,127,"무충돌 성공" if r["success"] else "무충돌 안착 실패",15,"kb",MINT if r["success"] else FG,"rm")
    label(d,20,170,"관절  (rad)",14,"kr",SOFT)
    label(d,w-116,170,"목표",15,"kb",GOLD,"rm")
    label(d,w-20,170,"실제",15,"kb",MINT,"rm")
    for j,n in enumerate(("Pan","Shoulder","Elbow","Wrist flex","Wrist roll","Grip")):
        y=201+j*28
        if j==t.joint:
            d.rounded_rectangle((10,y-13,w-10,y+13),4,fill="#2a405a")
        label(d,20,y,n,15,"en")
        label(d,w-116,y,f"{ctrl[k,j]: .3f}",16,"mono",GOLD,"rm")
        label(d,w-20,y,f"{q[frame,j]: .3f}",16,"mono",MINT,"rm")
    top,bot=407,h-45
    if bot-top>=42:
        label(d,20,383,JOINTS[t.joint].upper(),15,"mono")
        label(d,w-20,383,"J   다음 관절",14,"kr",SOFT,"rm")
        measured=q[:,t.joint]
        expected=ctrl[:,t.joint]
        lo=min(float(measured.min()),float(expected.min()))
        hi=max(float(measured.max()),float(expected.max()),lo+.01)
        span=w-40
        d.rectangle((20,top,w-20,bot),fill=BG)
        for i in range(1,4):
            x=20+int(span*i/4)
            d.line((x,top,x,bot),fill=EDGE)
        for arr,col in ((expected,GOLD),(measured,MINT)):
            indices=np.linspace(0,len(arr)-1,span+1).astype(int)
            ys=(bot-5-(arr[indices]-lo)/(hi-lo)*(bot-top-10)).astype(int)
            d.line([(20+u,int(v)) for u,v in enumerate(ys)],fill=col,width=2)
        x=20+int(span*t.t/DURATION)
        d.line((x,top,x,bot),fill=FG,width=2)
        label(d,20,bot+21,"0 s",14,"mono",SOFT)
        label(d,w-20,bot+21,"12 s",14,"mono",SOFT,"rm")
    return im


def player(m,trace,args,snapshot=None):
    poses,commands,rows=trace
    t=Timeline(args,rows)
    d=mj.MjData(m)
    scene=mj.MjvScene(m,maxgeom=3000)
    opt=mj.MjvOption()
    orbit=mj.MjvCamera()
    mj.mjv_defaultCamera(orbit)
    orbit.lookat[:]=[.145,.045,.116]
    orbit.distance=.82
    orbit.azimuth=114.
    orbit.elevation=-34.
    fixed=[]
    for camera in ("top","wrist_cam"):
        cam=mj.MjvCamera()
        cam.type=mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid=m.camera(camera).id
        fixed.append(cam)
    cams=[orbit,*fixed]
    head,foot,panel=60,124,326
    need(glfw.init(),"GLFW를 시작할 수 없습니다. 그래픽 드라이버를 확인하세요.")
    win=ctx=None
    try:
        # MuJoCo's offscreen renderer leaves the GLFW visibility hint off on Windows.
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE,glfw.TRUE if snapshot is None else glfw.FALSE)
        glfw.window_hint(glfw.SAMPLES,4)
        win=glfw.create_window(1280,780,"SO-101  |  SmolVLA  |  15 scenarios",None,None)
        need(win,"MuJoCo 창 생성 실패")
        glfw.make_context_current(win)
        glfw.swap_interval(1 if snapshot is None else 0)
        glfw.set_window_size_limits(win,990,655,glfw.DONT_CARE,glfw.DONT_CARE)
        ctx=mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW,ctx)

        def keycb(win,key,scan,action,mods):
            if action!=glfw.PRESS and not (action==glfw.REPEAT and key in
                    (glfw.KEY_LEFT,glfw.KEY_RIGHT,glfw.KEY_COMMA,glfw.KEY_PERIOD)):
                return
            if key==glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win,True)
            else:
                t.handle(key)

        def xy():
            x,y=glfw.get_cursor_pos(win)
            u,v=glfw.get_window_size(win)
            w,h=glfw.get_framebuffer_size(win)
            return x*w/max(1,u),y*h/max(1,v),w,h

        def press(win,button,action,mods):
            x,y,w,h=xy()
            if action==glfw.RELEASE:
                t.drag=None
                return
            if y>=h-foot:
                if button==glfw.MOUSE_BUTTON_LEFT and w>40:
                    f=min(1.,max(0.,(x-20)/(w-40)))
                    if 53<=y-h+foot<=89:
                        t.i=min(N-1,int(f*N))
                        t.t=0
                    elif 24<=y-h+foot<=52:
                        t.t=f*DURATION
                        t.drag=("seek",x,y)
                return
            if x<w-panel and y>=head:
                t.drag=(button,x,y)

        def cursor(win,xpos,ypos):
            if t.drag is None:
                return
            button,x0,y0=t.drag
            x,y,w,h=xy()
            if button=="seek":
                t.t=DURATION*min(1.,max(0.,(x-20)/max(1,w-40)))
                return
            t.drag=(button,x,y)
            t.camera=0
            mode=(mj.mjtMouse.mjMOUSE_ROTATE_V if button==glfw.MOUSE_BUTTON_LEFT
                  else mj.mjtMouse.mjMOUSE_MOVE_V)
            scale=max(1,h-head-foot)
            mj.mjv_moveCamera(m,mode,(x-x0)/scale,(y-y0)/scale,scene,orbit)

        def scroll(win,dx,dy):
            t.camera=0
            mj.mjv_moveCamera(m,mj.mjtMouse.mjMOUSE_ZOOM,0.,-.055*dy,scene,orbit)

        glfw.set_key_callback(win,keycb)
        glfw.set_mouse_button_callback(win,press)
        glfw.set_cursor_pos_callback(win,cursor)
        glfw.set_scroll_callback(win,scroll)
        last=time.perf_counter()
        while not glfw.window_should_close(win):
            glfw.poll_events()
            now=time.perf_counter()
            w,h=glfw.get_framebuffer_size(win)
            if w<=panel or h<=head+foot or glfw.get_window_attrib(win,glfw.ICONIFIED):
                glfw.wait_events_timeout(.1)
                last=time.perf_counter()
                continue
            if not t.drag and snapshot is None:
                t.advance(now-last)
            last=now
            frame=min(poses.shape[1]-1,round(t.t/m.opt.timestep))
            k=min(TICKS-1,int(frame*m.opt.timestep*FPS+1.e-10))
            q,ctrl=poses[t.i],commands[t.i]
            d.time=frame*m.opt.timestep
            d.qpos[:]=q[frame]
            d.ctrl[:]=ctrl[k]
            mj.mj_forward(m,d)
            mj.mjv_updateScene(m,d,opt,None,cams[t.camera],mj.mjtCatBit.mjCAT_ALL,scene)
            viewport=mj.MjrRect(0,foot,w-panel,h-head-foot)
            mj.mjr_render(viewport,scene,ctx)
            paint(header(w,head,t),0,h-head,ctx)
            paint(side(panel,h-head-foot,t,q,ctrl,frame,k),w-panel,foot,ctx)
            paint(footer(w,foot,t),0,0,ctx)
            if snapshot is not None:
                rgb=np.zeros((h,w,3),np.uint8)
                mj.mjr_readPixels(rgb,None,mj.MjrRect(0,0,w,h),ctx)
                if snapshot:
                    Image.fromarray(rgb[::-1]).save(snapshot)
                need(rgb.max()>0,"화면 읽기 실패")
                break
            glfw.swap_buffers(win)
            if not t.play:
                glfw.wait_events_timeout(.035)
                last=time.perf_counter()
            else:
                delay=1/90-(time.perf_counter()-now)
                if delay>0:
                    time.sleep(delay)
    finally:
        if ctx is not None:
            ctx.free()
        if win:
            glfw.destroy_window(win)
        glfw.terminate()


def check(m,plan,args):
    # Validate the supplied plan and viewer with an unmoving diagnostic pose.
    _,layouts,rows,labels=plan
    d=reset_world(m,layouts[0])
    ref=Contacts(m,labels[0],1).report(d,"",50,0)
    ref["first_pair"]=""
    demo=[dict(ref,requested=labels[i%3].key,task=labels[i%3].text,layout=i//3+1) for i in range(N)]
    x=Timeline(args,demo)
    x.i,x.t,x.play,x.loop=0,0.,True,False
    x.handle(glfw.KEY_1)
    x.handle(glfw.KEY_SPACE)
    x.advance(8)
    need(x.t==0,"일시정지 오류")
    x.handle(glfw.KEY_SPACE)
    x.handle(glfw.KEY_UP)
    x.advance(1)
    need(x.t==1.25,"배속 오류")
    x.handle(glfw.KEY_1)
    x.advance(12.)
    need(x.i==1 and x.t==1.25,"연속 재생 오류")
    x.advance(180.)
    need(x.i==14 and x.t==DURATION and not x.play,"끝 처리 오류")
    x.handle(glfw.KEY_SPACE)
    need(x.i==0 and x.t==0. and x.play,"다시 재생 오류")
    poses=np.broadcast_to(d.qpos,(N,round(DURATION/m.opt.timestep)+1,m.nq))
    ctrls=np.broadcast_to(d.ctrl,(N,TICKS,6))
    player(m,(poses,ctrls,demo),args,snapshot="")
    print("OK | 15개 배치 및 지시 조합, Space, 배속, 장면 전환, 숨김 창 렌더링 확인")


def main():
    parser=argparse.ArgumentParser(description="SO-101 SmolVLA MuJoCo replay")
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--robot-xml",type=Path)
    parser.add_argument("--output",type=Path,default=CACHE_BASE)
    parser.add_argument("--speed",type=float,choices=SPEEDS,default=1.)
    parser.add_argument("--start",type=int,choices=range(1,N+1),default=1)
    parser.add_argument("--paused",action="store_true")
    parser.add_argument("--loop",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    print("SO-101  |  SmolVLA  |  15개 시나리오 연속 재생")
    print("기준 평가",args.run,flush=True)
    plan=load_plan(args.run)
    config=plan[0]["arguments"]
    model=args.model or Path(config["model"])
    xml=robot_path(args.robot_xml or config.get("robot_xml"))
    m=build_world(xml)
    if args.check:
        check(m,plan,args)
        return
    out=cache_folder(args.run,model,xml,args.output)
    out.mkdir(parents=True,exist_ok=True)
    print("궤적 및 관절 기록",out,flush=True)
    if args.refresh or not (out/"trace.npz").is_file():
        print("기존 기록과 같은 조건으로 궤적을 다시 생성합니다. 창은 계산 후 열립니다.",flush=True)
        policy=Policy(model)
        regenerate(m,policy,plan,out)
        del policy
        import torch
        torch.cuda.empty_cache()
    else:
        print("저장된 궤적을 재생합니다.")
    trace=load_trace(m,out)
    print("Space 재생/일시정지 | 위/아래 배속 | 1 정속 | P/N 전환 | C 시점 | F 충돌 | ESC 종료")
    player(m,trace,args)


if __name__=="__main__":
    main()
