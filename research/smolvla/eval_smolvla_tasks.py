"""SO-101 SmolVLA | VS Code / Windows | MuJoCo placement and contact audit.

Run Python File로 실행합니다. 모델은 홈 폴더 아래 SO-101-learning/research/smolvla/pretrained_model,
결과는 SO-101-learning/outputs/smolvla_task_eval/place_실행시각에 저장합니다.
같은 배치와 같은 노이즈에서 빨강, 초록, 노랑 자연어 지시만 바꿉니다.
마지막 물리 상태에서 통 바닥에 닿고 로봇과 떨어진 큐브를 확인합니다.
의도한 파지, 놓기와 큐브의 작업대 지지를 제외한 물리 접촉을 따로 기록합니다.
접촉 강도나 인양 높이로 통과 여부를 정하지 않습니다. 순간 접촉도 기록합니다.

    --per-task 5      Five paired layouts, all three commands on each layout
    --task red        Run just one color (repeat --task for several)
    --stride 5        Optional shorter action horizon (saved default is 50)
    --no-gif          Skip GIF recording
    --check           CPU wiring and contact check, no model inference

Simulation only. No training, external robot control or demonstration downloads.
Scene and prompts follow caspar/so101_multicolor_sim, ady95/physicalai_tutorial
revision f4bd703ee0be5db3a2929b041ef97e67721ee922. The contact audit is local.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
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


def write_tables(out, rows, events, labels):
    save_csv(out/"trials.csv",rows)
    with (out/"collisions.csv").open("w", encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["layout","requested","start_s","last_seen_s",
                                       "collision","geom_a","geom_b"])
        w.writeheader()
        w.writerows(events)
    summary, matrix = [], []
    columns = [*COLORS, "none", "multiple"]
    for key in [lab.key for lab in labels]+["total"]:
        items = [r for r in rows if key=="total" or r["requested"]==key]
        n = len(items)
        wins = sum(r["success"] for r in items)
        summary.append(dict(requested=key,trials=n,placed=sum(r["target_placed"] for r in items),
                            collision_trials=sum(r["collision"] for r in items),
                            collision_free_placements=wins,success_rate=wins/n))
        if key!="total":
            matrix.append(dict(requested=key,**{c:sum(r["outcome"]==c for r in items) for c in columns}))
    save_csv(out/"summary.csv",summary)
    save_csv(out/"placement_matrix.csv",matrix)
    return summary, matrix


def plot_matrix(out, summary, matrix):
    from PIL import Image, ImageDraw
    im = Image.new("RGB",(1220,266+112*len(matrix)),"#f6f8fc")
    draw = ImageDraw.Draw(im)
    total = summary[-1]
    draw.text((38,24),"SO-101   /   Final placement",font=font(34,True),fill="#112d46")
    draw.text((40,80),f"Collision-free placements   {total['collision_free_placements']} / {total['trials']}"
              f"      |      Target placed   {total['placed']}      |      Trials with collisions   "
              f"{total['collision_trials']}",font=font(21),fill="#16695d")
    cols = [*COLORS,"none","multiple"]
    draw.text((40,147),"Requested",font=font(22,True),fill="#385573")
    for j,c in enumerate(cols):
        draw.text((292+196*j,161), c, anchor="mm", font=font(22,True),fill="#385573")
    for i,row in enumerate(matrix):
        y = 187+112*i
        n = summary[i]["trials"]
        draw.text((40,y+49), row["requested"], anchor="lm",font=font(24,True),fill="#183650")
        for j,c in enumerate(cols):
            x = 197+196*j
            highlight = c==row["requested"]
            fill = ("#0e7768" if highlight else "#f7dfd4") if row[c] else "#e6edf5"
            ink = "#ffffff" if highlight and row[c] else "#172e47"
            draw.rounded_rectangle((x,y,x+188,y+101),radius=10,fill=fill)
            draw.text((x+94,y+34), str(row[c]),anchor="mm",font=font(31,True),fill=ink)
            draw.text((x+94,y+74), f"{row[c]/n:.0%}",anchor="mm",font=font(18),fill=ink)
    draw.text((40,im.height-49),"Columns show released cubes on the bin floor. Collision status is reported separately.",
              font=font(20),fill="#425d78")
    im.save(out/"placement_matrix.png")


def font(size, bold=False):
    from PIL import ImageFont
    face = "segoeuib.ttf" if bold else "segoeui.ttf"
    for path in (Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / face,
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class LayoutGif:
    """Keep one layout in memory. Captions never cover pixels passed to the model."""
    def __init__(self, layout, labels):
        self.layout = layout
        self.keys = [lab.key for lab in labels]
        self.frames = []
        self.bold, self.small = font(18, True), font(15)
        self.palette = None

    def append(self, panels, seconds, checks, final):
        from PIL import Image, ImageDraw
        w, h = panels[0].shape[1], panels[0].shape[0]
        picture = Image.new("RGB", (w * len(panels), h + 82), "#132439")
        draw = ImageDraw.Draw(picture)
        for i,(rgb,key) in enumerate(zip(panels, self.keys, strict=True)):
            x = i*w
            picture.paste(Image.fromarray(rgb), (x,46))
            if x:
                draw.line((x,0,x,h+45),fill="#607488",width=1)
            draw.ellipse((x+13,16,x+27,30), fill=SWATCH[key])
            draw.text((x+36,22), "Pick " + key, font=self.bold, fill="white", anchor="lm")
            draw.text((x+w-12,23), f"#{self.layout:02d}    {seconds:04.1f} s", font=self.small,
                      fill="#c2d9ef", anchor="rm")
            if checks[i].events:
                hit = checks[i].events[0]
                note = f"HIT {hit['start_s']:.3f}s  {hit['collision']}"
                ink = "#ff997e"
            else:
                note, ink = "No collision", "#7de4c4"
            if final:
                note += "  |  " + ("Placed" if key in checks[i].released() else "Miss")
            draw.text((x+8,h+63), note, font=self.small, fill=ink, anchor="lm")
        if self.palette is None:
            # Reserve the warning color even when the layout starts without a collision.
            draw.point((0,h+81),fill="#ff997e")
            self.palette = picture.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        self.frames.append(picture.quantize(palette=self.palette, dither=Image.Dither.NONE))

    def save(self, dest):
        # Playback at 10 fps, plus a pause on the actual last frame.
        temp = dest.with_suffix(".part")
        self.frames[0].save(temp, format="GIF", save_all=True, append_images=self.frames[1:],
                            duration=[100]*(len(self.frames)-1)+[1100], loop=0, optimize=False)
        temp.replace(dest)
        self.frames.clear()


def run_sim(policy, labels, args, out):
    import mujoco as mj
    m = build_world(robot_path(args.robot_xml))
    steps = round(1/(FPS*m.opt.timestep))
    need(np.isclose(steps*m.opt.timestep,1/FPS), "시뮬레이터 제어 주기 오류")
    stride = args.stride or policy.cfg.n_action_steps
    need(1<=stride<=policy.chunk, "stride 범위 오류")
    rng = np.random.default_rng(args.seed)
    layouts = [sample_layout(rng) for _ in range(args.per_task)]
    save_json(out/"layouts.json",[dict(zip(COLORS,pts.tolist())) for pts in layouts])
    names = [lab.text for lab in labels]
    rows, events = [], []
    T = 12*FPS
    print(f"배치 {len(layouts)}개, 지시문 {len(names)}개, 관찰 간격 {stride}스텝")
    print(f"물리 접촉 기록 간격 {m.opt.timestep*1000:g} ms, 마지막 상태에서 통 바닥 접촉과 놓기 확인")
    with mj.Renderer(m,height=240,width=320) as renderer, tqdm(
            total=T*len(layouts), desc="MuJoCo",unit="tick") as progress:
        for i,layout in enumerate(layouts):
            ds = [reset_world(m,layout) for _ in labels]
            checks = [Contacts(m,lab,i+1) for lab in labels]
            seed = args.seed*10000+i*1000
            gif = LayoutGif(i+1,labels) if args.gif else None
            gif_name = f"layout_{i+1:02d}.gif" if gif else ""
            for step in range(T):
                if step%stride==0:
                    frames = np.stack([image(renderer,d,"top") for d in ds])
                    wrist = np.stack([image(renderer,d,"wrist_cam") for d in ds])
                    states = np.stack([d.qpos[:6].copy() for d in ds])
                    if step==0:
                        need((frames==frames[:1]).all() and (wrist==wrist[:1]).all() and
                             (states==states[:1]).all(), "지시문별 초기 관찰 불일치")
                    batch = policy.encode(states,frames,wrist,names)
                    actions = policy.predict(batch,seed+step)
                for d,check,action in zip(ds,checks,actions[:,step%stride],strict=True):
                    d.ctrl[:] = np.clip(action,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
                    before = d.time
                    for _ in range(steps):
                        t = d.time
                        mj.mj_step(m,d)
                        check.observe(d,t)
                    mj.mj_forward(m,d)
                    need(np.isfinite(d.qpos).all() and abs(d.time-before-1/FPS)<1e-7,
                         "MuJoCo 물리 오류. 해당 배치는 채점하지 않습니다.")
                    if step==T-1:
                        check.observe(d,d.time)
                if gif and step%2==1:
                    gif.append([image(renderer,d,"top") for d in ds],(step+1)/FPS,checks,step==T-1)
                progress.update()
            for d,check in zip(ds,checks,strict=True):
                row = check.report(d,gif_name,stride,seed)
                rows.append(row)
                events.extend(check.events)
                tqdm.write(f"배치 {i+1:02} | {row['requested']:6} | 안착 {row['target_placed']} | "
                           f"충돌 {row['collision']} {row['first_collision']} | 성공 {row['success']}")
            summary,matrix = write_tables(out,rows,events,labels)
            plot_matrix(out,summary,matrix)
            if gif:
                progress.set_postfix_str(f"GIF {i+1}/{len(layouts)}")
                gif.save(out/gif_name)
            progress.set_postfix_str(f"success={summary[-1]['collision_free_placements']}/{len(rows)}")
    return summary


def arguments():
    p=argparse.ArgumentParser(description="SmolVLA paired SO-101 placement and collision audit")
    p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--output",type=Path,default=ROOT/"outputs"/"smolvla_task_eval")
    p.add_argument("--per-task",type=int,default=5)
    p.add_argument("--task",action="append",help="Exact instruction, task ID or color")
    p.add_argument("--seed",type=int,default=73017)
    p.add_argument("--stride",type=int,help="Control ticks per observation, default from model")
    p.add_argument("--gif",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--robot-xml",type=Path,help="Local robotstudio_so101/so101.xml")
    p.add_argument("--check",action="store_true",help="CPU scene, contact and processor tests only")
    return p.parse_args()


def check_mode(args):
    import mujoco as mj
    print("CPU 구성 확인. 모델 추론은 하지 않습니다.")
    m=build_world(robot_path(args.robot_xml))
    d=reset_world(m,sample_layout(np.random.default_rng(args.seed)))
    # Known positive and negative controls, in a disposable physics state.
    test=reset_world(m,sample_layout(np.random.default_rng(args.seed)))
    test.joint("free_red").qpos[:3]=[.05,.22,.021]
    check=Contacts(m,task_labels(None)[0],1)
    for _ in range(100):
        t=test.time
        mj.mj_step(m,test)
        check.observe(test,t)
    mj.mj_forward(m,test)
    check.observe(test,test.time)
    need(check.released()==["red"] and not check.events, "통 바닥 접촉 검사 실패")
    need(check.classify("jaw","red") is None and check.classify("jaw","green") and
         check.classify("robot","wall") and check.classify("red","wall"), "접촉 분류 검사 실패")
    p=Policy(args.model,check=True)
    with mj.Renderer(m,height=240,width=320) as renderer:
        x,y=(image(renderer,d,k) for k in ("top","wrist_cam"))
    q=np.repeat(d.qpos[None,:6].copy(),3,axis=0)
    b=p.encode(q,np.stack([x]*3),np.stack([y]*3),list(PROMPTS.values()))
    np.testing.assert_allclose(b[STATE].numpy(),(q-p.stats[STATE+".mean"])/(p.stats[STATE+".std"]+1e-8),
                               atol=1e-4,rtol=1e-4)
    z=p.post(p.torch.zeros(3,p.chunk,6))
    need(tuple(z.shape)==(3,p.chunk,6),"postprocessor shape error")
    np.testing.assert_allclose(z[0,0].numpy(),p.stats["action.mean"],atol=1e-6)
    print(f"OK | MuJoCo {mj.__version__} | top/wrist {x.shape} | 3 distinct prompts | output {tuple(z.shape)}")


def main():
    args = arguments()
    need(args.per_task>0 and 0<=args.seed<10**9 and (args.stride is None or args.stride>0),
         "평가 횟수, 시드 또는 관찰 간격을 확인하세요.")
    print("SmolVLA | SO-101 | MuJoCo placement")
    print("Python",sys.executable)
    print("모델",args.model)
    for f in ("model.safetensors","train_config.json","config.json","policy_preprocessor.json",
              "policy_postprocessor.json","tokenizer/tokenizer.json"):
        need((args.model/f).is_file(),f"파일 확인 필요 {args.model/f}")
    train=read_json(args.model/"train_config.json")
    need(train["dataset"]["repo_id"]==MULTI,"최종 Multicolor 모델 폴더를 지정하세요.")
    if args.check:
        check_mode(args)
        return
    labels = task_labels(args.task)
    for lab in labels:
        print(f"[{lab.key}] {lab.text}")
    out = args.output/("place_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    print("결과 폴더",out,flush=True)
    record={"arguments":vars(args), "source":MULTI, "tasks":[vars(x) for x in labels],
            "packages":{k:version(k) for k in ("lerobot","torch","transformers","numpy","mujoco","Pillow")},
            "placement":"Target in contact with bin floor and detached from robot at final state.",
            "collision":"Any active unexpected geometry contact during the rollout, including wall contact.",
            "allowed":"Cubes on table, target touching jaw surfaces, target touching bin floor.",
            "success":"Target placed and no collision. No lift, force, duration or speed threshold.",
            "status":"running"}
    save_json(out/"run.json",record)
    try:
        policy=Policy(args.model)
        record["gpu"]=policy.torch.cuda.get_device_name(0)
        record["summary"]=run_sim(policy,labels,args,out)
        record["status"]="complete"
    except BaseException as exc:
        record["status"]="incomplete"
        record["error"]=repr(exc)
        raise
    finally:
        save_json(out/"run.json",record)
    for r in record["summary"]:
        print(f"{r['requested']:6}  안착 {r['placed']}/{r['trials']}  충돌이 있었던 시도 {r['collision_trials']}  "
              f"무충돌 안착 {r['collision_free_placements']}/{r['trials']} ({r['success_rate']:.1%})")
    print("완료",out)


if __name__=="__main__":
    main()


