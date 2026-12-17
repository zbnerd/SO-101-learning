"""Replay closed-loop trials. --bag DIR opens recorded MuJoCo states, --ik the IK demo."""
import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import ttk

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageTk
import phase09_objects as obj

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT/"figures/phase09"
SOURCES = ROOT/"results/phase09_telemetry"
CSV_ROOT = ROOT/"results/phase09_playback"
CONTROL_DIR = PLOTS/"control_replay"
CONDITIONS = {
    "original":"원래 정책",
    "F":"F  ·  팔 지연 3 + 감쇠 4배",
    "J":"J  ·  F + 그리퍼 힘 한도 2배",
    "B":"B  ·  관절·명령 범위 변경",
    "C":"C  ·  팔 감쇠 4배",
    "D":"D  ·  전 축 지연 2",
    "E":"E  ·  속도·가속도 제한",
    "G":"G  ·  팔 지연 3",
    "h8":"관절 이력 유지  ·  3초",
    "zero":"관절 변위 0  ·  3초",
    **{f"pulse{x}":f"첫 명령 {x}%  ·  4프레임" for x in (100,75,50,25,0)},
}
JOINTS = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
POLICIES = {"bc":"BC  ·  8 epoch", "diffusion":"Diffusion  ·  29 epoch",
            "hybrid":"BC 80% + Diffusion 20%", "act":"ACT  ·  초기 5Hz 학습"}
DARK, CARD, WHITE, MUTED, GREEN = "#0d1520","#172435","#eaf3ff","#9eafc5","#65dfce"
FONT = "Noto Sans CJK KR"
PHASE = dict(ready="시작 자세",approach="접근",lower="내려가기",settle="정렬",grasp="집기",
             lift="들어 올리기",transfer="통으로 이동",place="통 위 정렬",release="놓기",
             withdraw="물러나기",settled="최종 상태")
PHASE["return"]="복귀"


class PlaybackCSV:
    """Write each traversed control frame, including frames skipped by display timing."""
    def __init__(self, root, sources=SOURCES):
        self.root=Path(root)
        self.sources=Path(sources)
        self.file=None
        self.path=None

    def begin(self, kind, seed, curve, frame, condition="original", extra=None):
        if self.file is not None:
            return
        folder=self.sources/kind/f"seed_{seed}"
        self.root.mkdir(parents=True,exist_ok=True)
        self.curve=curve
        self.kind,self.seed=kind,seed
        self.next_frame=frame
        self.tables=[]
        self.condition=condition
        self.extra=extra
        columns=["model","seed","frame","sim_time_s","bag_time_ns","speed","condition"]
        for name in (("joints","actions","gripper") if condition in ("original","bag") else ()):
            path=folder/f"{name}.csv"
            if not path.is_file():
                continue
            with path.open(newline="") as f:
                reader=csv.reader(f)
                fields=next(reader)
                rows=list(reader)
            if len(rows)!=len(curve)-(name=="actions") or any(
                    r[:3]!=[kind,str(seed),str(i)] or len(r)!=len(fields) for i,r in enumerate(rows)):
                raise ValueError(f"프레임이 일치하지 않습니다. {path}")
            columns.extend(fields[5:])
            self.tables.append((rows,len(fields)-5))
        if not self.tables:
            columns.extend("q_rad_"+n for n in JOINTS)
        columns.extend(f"{item}_{k}" for item in obj.ITEMS for k in ("x","y","z","qw","qx","qy","qz"))
        if extra is not None:
            names,sensors,commands=extra
            if sensors.shape!=(len(curve),len(names)) or commands.shape!=(len(curve)-1,12):
                raise ValueError("재생 구간과 센서·명령 길이가 다릅니다.")
            columns.extend(names)
            columns.extend(f"{prefix}_{n}" for prefix in ("before_rad","applied_rad") for n in JOINTS)
        prefix=f"playback_{kind}_{condition}_seed_{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        self.path=self.root/(prefix+".csv")
        n=0
        while True:
            try:
                self.file=self.path.open("x",newline="")
                break
            except FileExistsError:
                n+=1
                self.path=self.root/f"{prefix}_{n}.csv"
        self.writer=csv.writer(self.file)
        self.writer.writerow(columns)
        print(f"재생 CSV 저장 중  {self.path}",flush=True)

    def through(self, frame, speed):
        if self.file is None or frame<self.next_frame:
            return
        for i in range(self.next_frame,frame+1):
            ns=10**9+(i*10**9+15)//30 if self.kind!="ik" and self.extra is None else ""
            row=[self.kind,self.seed,i,f"{i/30:.9f}",ns,speed,self.condition]
            for rows,width in self.tables:
                row.extend(rows[i][5:] if i<len(rows) else [""]*width)
            row.extend(self.curve[i,6:] if self.tables else self.curve[i])
            if self.extra is not None:
                _,sensors,commands=self.extra
                row.extend(sensors[i])
                row.extend(commands[i] if i<len(commands) else [""]*12)
            self.writer.writerow(row)
        self.next_frame=frame+1
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file=None
            self.tables=[]
            self.extra=None


def read_tracks(ik):
    records = {}
    for kind in (["ik"] if ik else POLICIES):
        path = PLOTS/("pick_poses.json.gz" if ik else f"{kind}_plot.json.gz")
        if not path.is_file():
            raise FileNotFoundError(f"재생용 궤적이 없습니다. {path}")
        with gzip.open(path,"rt") as f:
            plot = json.load(f)
        meta = plot["results"]
        curves = [np.asarray(t) for t in plot["curves"]]
        if ik:
            assert hashlib.sha256(path.read_bytes()).hexdigest()=="0bd034ea89e8a9130f5eb4c50a57b4c2090319550705ab2578d16f3c6ccffb0a"
        else:
            assert meta["kind"]==kind and meta["bin_radius"]==obj.BIN_RADIUS
            assert meta["geometry_sha256"]==hashlib.sha256(Path(obj.__file__).read_bytes()).hexdigest()
            if records:
                first = records["bc"][0]
                assert [e["scene"] for e in meta["episodes"]]==[e["scene"] for e in first["episodes"]]
        assert mj.__version__==meta["mujoco"] and tuple(meta["items"])==obj.ITEMS
        assert [s["scene"]["seed"] for s in meta["episodes"]]==[11,23,37,53,71]
        for row, curve in zip(meta["episodes"],curves,strict=True):
            assert curve.shape==(row["scores"]["steps"]+1,34) and np.isfinite(curve).all()
        records[kind] = meta,curves
    return records


def read_control(kind,condition,base):
    """Read verified poses and matching sensor rows, never substitute baseline sensors."""
    with np.load(CONTROL_DIR/f"{kind}_{condition}.npz",allow_pickle=False) as pack:
        meta=json.loads(str(pack["meta"]))
        curves,sensors,commands=(pack[k] for k in ("poses","sensors","commands"))
        names=pack["names"].tolist()
    steps=meta["episodes"][0]["scores"]["steps"]
    if (meta["mujoco"]!=mj.__version__ or meta["revision"]!=base["revision"] or
            meta["geometry_sha256"]!=base["geometry_sha256"] or meta["kind"]!=kind or
            meta["condition"]!=condition or meta["fps"]!=30 or tuple(meta["items"])!=obj.ITEMS or
            [s["scene"] for s in meta["episodes"]]!=[s["scene"] for s in base["episodes"]] or
            curves.shape!=(5,steps+1,34) or sensors.shape!=(5,steps+1,len(names)) or
            commands.shape!=(5,steps,12) or not all(np.isfinite(x).all() for x in (curves,sensors,commands))):
        raise ValueError(f"시드 또는 제어 기록이 일치하지 않습니다. {kind} {condition}")
    return meta,curves,(names,sensors,commands)


def read_bag(path, model):
    """Read CDR without publishing to ROS. Restore qpos from mjSTATE_INTEGRATION."""
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import Float64MultiArray, String

    reader=SequentialReader()
    reader.open(StorageOptions(uri=str(path),storage_id="mcap"),ConverterOptions("cdr","cdr"))
    keys=("run","mujoco/integration","gripper","limit_mask")
    prefix="/so101_sim/"
    reader.set_filter(StorageFilter(topics=[prefix+k for k in keys]))
    rows={k:[] for k in keys}
    state=mj.mjtState.mjSTATE_INTEGRATION
    size=mj.mj_stateSize(model,state)
    data=mj.MjData(model)
    while reader.has_next():
        name,raw,ns=reader.read_next()
        key=name.removeprefix(prefix)
        i=len(rows[key])
        if ns!=10**9+(i*10**9+15)//30:
            raise ValueError(f"시각 불일치 {key} {i}")
        if key=="run":
            value=json.loads(deserialize_message(raw,String).data)
        else:
            value=np.asarray(deserialize_message(raw,Float64MultiArray).data)
            if not np.isfinite(value).all():
                raise ValueError(f"유효하지 않은 값 {key} {i}")
            if key=="mujoco/integration":
                if value.shape!=(size,):
                    raise ValueError("MuJoCo 상태 크기가 일치하지 않습니다.")
                mj.mj_setState(model,data,value,state)
                if abs(data.time-i/30)>1e-6:
                    raise ValueError("MCAP 시각과 물리 시계가 일치하지 않습니다.")
                value=data.qpos.copy()
        rows[key].append(value)
    meta,=rows["run"]
    return meta,*(np.asarray(rows[k]) for k in keys[1:])


class Player:
    def __init__(self, window, ik=False, bag=None, csv_root=CSV_ROOT, condition="original"):
        self.window=window
        self.playing=False
        self.step=0
        self.drag=None
        self.photo=None
        self.dirty=True
        self.ik=ik
        self.log=PlaybackCSV(csv_root)
        self.condition="original"
        self.extra=None
        self.records=read_tracks(ik)
        self.meta,self.curves=next(iter(self.records.values()))
        self.runs=self.meta["episodes"]
        root=Path.home()/".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"/self.meta["revision"]
        if not (root/"robotstudio_so101/so101.xml").is_file():
            raise FileNotFoundError(f"SO-101 XML·메시 캐시가 필요합니다. {root}")
        self.model=obj.build(mj,root,circular=not ik)
        self.bag=None
        if bag is not None:
            meta,curve,loads,masks=read_bag(bag,self.model)
            kind=meta["model"]
            recorded,curves=self.records[kind]
            index=next(i for i,r in enumerate(recorded["episodes"]) if r["scene"]==meta["scene"])
            score=recorded["episodes"][index]["scores"]
            if (meta["mujoco"]!=mj.__version__ or meta["revision"]!=recorded["revision"] or
                    meta["command_sha256"]!=score["commands_sha256"] or
                    loads.shape!=(1441,3) or masks.shape!=(1440,12) or
                    curve.shape!=curves[index].shape or not np.allclose(curve,curves[index],rtol=0,atol=5.001e-7)):
                raise ValueError("선택한 기록과 Phase 9c의 시드·명령·궤적이 일치하지 않습니다.")
            curves[index]=curve
            self.bag=(kind,index,loads,masks)
        self.data=mj.MjData(self.model)
        self.model.vis.quality.offsamples=1
        self.renderer=mj.Renderer(self.model,height=600,width=900)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model,self.cam)
        self.cam.lookat[:]=[.13,0,.085]
        self.reset_camera()
        self.options=mj.MjvOption()
        self.options.sitegroup[:]=0
        self.pads=[self.model.geom(n).id for n in ("left_pad","right_pad")]
        self.object_ids=[self.model.body(n).id for n in obj.ITEMS]
        window.title("SO-101   |   MuJoCo   ·   "+("역기구학(IK) 시연" if ik else "학습 정책 비교   ·   CSV 자동 저장"))
        window.configure(bg=DARK)
        window.geometry("1210x850")
        window.minsize(1060,800)
        self.ui()
        if self.bag:
            self.policy.current(list(POLICIES).index(self.bag[0]))
            self.selector.current(self.bag[1])
            self.change_policy()
        elif not ik:
            self.change_policy(requested=condition)
        else:
            self.choose()
        window.protocol("WM_DELETE_WINDOW",self.close)
        window.bind("<space>",lambda _:self.toggle())
        window.bind("<Left>",lambda _:self.seek(self.step-1))
        window.bind("<Right>",lambda _:self.seek(self.step+1))
        self.update()

    def reset_camera(self):
        self.cam.azimuth=115
        self.cam.elevation=-40
        self.cam.distance=.81
        self.dirty=True

    def ui(self):
        w=self.window
        def lab(parent,text,size=11,fg=WHITE,bg=DARK,bold=False):
            return tk.Label(parent,text=text,font=(FONT,size,"bold" if bold else "normal"),fg=fg,bg=bg,anchor="w")
        def btn(parent,name,handler,accent=False):
            return tk.Button(parent,text=name,command=handler,bg=GREEN if accent else "#273950",
                fg=DARK if accent else WHITE,borderwidth=0,font=(FONT,11,"bold"),padx=14,pady=6,cursor="hand2")
        def drop(parent,values,width,handler):
            combo=ttk.Combobox(parent,state="readonly",values=values,width=width,font=(FONT,11))
            combo.current(0)
            combo.bind("<<ComboboxSelected>>",handler)
            return combo
        style=ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",padding=7,arrowsize=18)
        w.option_add("*TCombobox*Listbox.font",(FONT,11))
        head=tk.Frame(w,bg=DARK)
        head.pack(fill="x",padx=22,pady=(14,10))
        lab(head,"SO-101   /   "+("IK" if self.ik else "학습 정책 비교"),16,GREEN,bold=True).pack(side="left")
        self.selector=drop(head,[f"Seed  {r['scene']['seed']}" for r in self.runs],11,self.choose)
        self.selector.pack(side="right")
        lab(head,"배치 시드",11,MUTED).pack(side="right",padx=10)
        if not self.ik:
            self.policy=drop(head,list(POLICIES.values()),23,self.change_policy)
            self.policy.pack(side="right",padx=(6,16))
            lab(head,"모델",11,MUTED).pack(side="right")
        self.view=drop(head,["자유 시점","상단","정면","손목"],10,self.change_view)
        self.view.pack(side="right",padx=(6,16))
        lab(head,"카메라",11,MUTED).pack(side="right")
        if not self.ik:
            bar=tk.Frame(w,bg=DARK)
            bar.pack(fill="x",padx=22,pady=(0,10))
            lab(bar,"실험 조건",11,MUTED).pack(side="left",padx=(0,10))
            self.experiment=drop(bar,["원래 정책"],31,self.change_condition)
            self.experiment.pack(side="left")
            self.measurement=lab(bar,"",10,GREEN)
            self.measurement.pack(side="left",padx=12)
        caption = ("역기구학(IK) 재생   ·   물체와 통의 초기 좌표 사용   ·   학습 정책 미사용" if self.ik else
                   "Kaggle 폐루프 결과 재생   ·   30Hz 관절 이력 + 상단·손목 영상   ·   모델 변경 시 같은 시점 유지")
        self.caption=caption+"   |   드래그로 회전 / 휠로 확대"
        self.footer=lab(w,self.caption,10,MUTED)
        self.footer.pack(side="bottom",anchor="w",padx=22,pady=(2,14))
        controls=tk.Frame(w,bg=DARK)
        controls.pack(side="bottom",fill="x",padx=22,pady=12)
        self.start=btn(controls,"▶ 재생",self.toggle,True)
        self.start.pack(side="left")
        btn(controls,"처음",lambda:self.seek(0)).pack(side="left",padx=7)
        self.csv_status=lab(controls,"CSV 자동 저장",9,GREEN)
        self.csv_status.pack(side="left")
        self.csv_status.configure(cursor="hand2")
        self.csv_status.bind("<Button-1>",self.open_csv_folder)
        btn(controls,"CSV 폴더",self.open_csv_folder).pack(side="left",padx=8)
        self.speed=drop(controls,["1×","0.5×","0.25×","0.1×","0.05×","2×","4×"],7,self.speed_change)
        self.speed.pack(side="right",padx=(14,0))
        self.time=lab(controls,"",11)
        self.time.pack(side="right")
        self.progress=tk.DoubleVar()
        self.slider=ttk.Scale(controls,from_=0,to=1,variable=self.progress,command=self.seek)
        self.slider.pack(side="left",fill="x",expand=True,padx=12)
        panel=tk.Frame(w,bg=CARD,width=270)
        panel.pack(side="right",fill="y",padx=(0,20))
        panel.pack_propagate(False)
        def note(text,size=11,color=WHITE,bold=False,top=6):
            item=lab(panel,text,size,color,CARD,bold)
            item.pack(fill="x",padx=16,pady=(top,0))
            return item
        note("현재 동작" if self.ik else "그리퍼에서 가장 가까운 물체",10,MUTED,top=14)
        self.stage=note("",14,GREEN,True)
        self.slot=note("",11,WHITE,top=14)
        note("시작 위치  ·  x, y (cm)",10,MUTED,top=12)
        self.xy=[note("") for _ in obj.ITEMS]
        self.precision=note("",10,GREEN,top=12)
        self.result_label=note("역기구학(IK) 최종 결과" if self.ik else "48초 결과  ·  물체별 최소 거리",10,MUTED,top=12)
        self.result=note("",14,WHITE,True)
        self.items=[]
        for k,name in enumerate(obj.TITLES):
            row=tk.Frame(panel,bg=CARD)
            row.pack(fill="x",padx=14,pady=4)
            lab(row,name,11,WHITE,CARD).pack(side="left")
            flag=lab(row,"",11,GREEN,CARD)
            flag.pack(side="right")
            self.items.append(flag)
            row.bind("<Button-1>",lambda _,i=k:self.skip(i))
            for child in row.winfo_children():
                child.configure(cursor="hand2")
                child.bind("<Button-1>",lambda _,i=k:self.skip(i))
        note("물체 이름을 눌러 구간 이동" if self.ik else "물체를 누르면 최근접 순간으로 이동",9,MUTED,top=8)
        if not self.ik:
            self.hits=note("",10,MUTED,top=12)
            self.clipped=note("",10,"#ffbd80")
        self.canvas=tk.Canvas(w,bg="#121e2d",highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=(20,12))
        self.canvas.bind("<Configure>",lambda _:self.change_view())
        self.canvas.bind("<Button-1>",lambda e:setattr(self,"drag",(e.x,e.y)))
        self.canvas.bind("<B1-Motion>",self.orbit)
        for button in (4,5):
            self.canvas.bind(f"<Button-{button}>",self.zoom)
        self.canvas.bind("<Double-Button-1>",lambda _:self.reset_camera())

    def skip(self,i):
        if self.ik:
            self.seek(next(t for t,label in self.run["events"] if label==f"{i}_approach"))
        else:
            self.seek(self.run["scores"]["nearest_frame"][i])

    def change_policy(self,*_,requested=None):
        kind=list(POLICIES)[self.policy.current()]
        self.options_by_key=[k for k in CONDITIONS if k=="original" or
                             (CONTROL_DIR/f"{kind}_{k}.npz").is_file()]
        self.experiment.configure(values=[CONDITIONS[k] for k in self.options_by_key])
        selection=requested or self.condition
        if requested and requested not in self.options_by_key:
            raise FileNotFoundError(f"재생용 실험 기록이 없습니다. {kind} {requested}")
        self.experiment.current(self.options_by_key.index(selection) if selection in self.options_by_key else 0)
        self.change_condition()

    def change_condition(self,*_):
        kind=list(POLICIES)[self.policy.current()]
        key=self.options_by_key[self.experiment.current()]
        self.meta,self.curves=self.records[kind]
        self.extra=None
        if key!="original":
            self.meta,self.curves,self.extra=read_control(kind,key,self.meta)
        previous=self.condition
        self.condition=key
        if key.startswith("pulse")!=previous.startswith("pulse"):
            self.speed.set("0.05×" if key.startswith("pulse") else "1×")
        self.runs=self.meta["episodes"]
        self.choose(keep_time=hasattr(self,"last") and self.last==len(self.curves[0])-1)

    def change_view(self,*_):
        self.dirty=True

    def orbit(self,e):
        if self.drag and self.view.current()==0:
            self.cam.azimuth-=.4*(e.x-self.drag[0])
            self.cam.elevation=np.clip(self.cam.elevation-.35*(e.y-self.drag[1]),-89,0)
            self.drag=e.x,e.y
            self.dirty=True

    def zoom(self,e):
        self.cam.distance=np.clip(self.cam.distance*(.90 if e.num==4 else 1.1),.24,1.8)
        self.dirty=True

    def choose(self,*_,keep_time=False):
        i=self.selector.current()
        self.run=self.runs[i]
        self.curve=self.curves[i]
        self.last=len(self.curve)-1
        self.slider.configure(to=self.last)
        scene=self.run["scene"]
        a=scene["bin_yaw"]
        self.model.body("bin").pos[:2]=scene["bin_xy"]
        self.model.body("bin").quat[:]=[np.cos(a/2),0,0,np.sin(a/2)]
        def xy(point):
            return f"{point[0]*100:5.1f},  {point[1]*100:5.1f}"
        self.slot.configure(text="통 중심   "+xy(scene["bin_xy"])+" cm")
        for j,label in enumerate(self.xy):
            label.configure(text=f"{obj.TITLES[j]}    {xy(scene['objects_xy'][j])}")
        scores=self.run["scores"]
        if self.ik:
            self.precision.configure(text="도달 검사   4개 물체 + 통 통과")
        else:
            n=sum(t>0 for t in scores["touch_frames"])
            self.precision.configure(text=f"손과 접촉한 물체   {n}/4")
            h=scores["hand_contacts"]
            self.hits.configure(text=f"손 접촉 프레임   통 {h['bin']}  ·  탁자 {h['table']}")
            limited=scores["limited"] if self.extra is not None else scores["clipped_frames"][1]
            limit=limited/scores["steps"]
            self.clipped.configure(text=f"관절 명령 제한   {limit:.1%} 프레임")
        short="grasp" not in scores
        if not self.ik:
            self.result_label.configure(text="초기 구간  ·  물체별 최소 거리" if short else "48초 결과  ·  물체별 최소 거리")
            self.footer.configure(text=self.caption if self.extra is None else
                "저장 명령으로 복원한 MuJoCo 궤적   ·   30Hz   |   ← → 한 프레임   ·   스페이스 재생 / 정지   ·   CSV 자동 저장")
        self.result.configure(text="파지 평가 제외" if short else
                              f"파지 {sum(scores['grasp'])}/4     배치 {sum(scores['placed'])}/4")
        for k,flag in enumerate(self.items):
            if short:
                flag.configure(text=f"{scores['min_mm'][k]/10:.1f} cm",fg=WHITE)
                continue
            held,placed=scores["grasp"][k],scores["placed"][k]
            status="성공" if held and placed else "통 안 · 파지 미확인" if placed else "배치 실패" if held else "파지 실패"
            if not self.ik and not held and not placed:
                status="접촉" if scores["touch_frames"][k] else "미접촉"
                status+=f"  {scores['min_mm'][k]/10:.1f} cm"
            flag.configure(text=status,fg=GREEN if held and placed else "#ffbd80")
        if not keep_time:
            self.reset_camera()
        self.seek(self.step if keep_time else 0)

    def speed_change(self,*_):
        self.origin=perf_counter()-self.step/self.rate()

    def open_csv_folder(self,*_):
        folder=self.log.root
        folder.mkdir(parents=True,exist_ok=True)
        subprocess.Popen(["xdg-open",str(folder.resolve())])

    def rate(self):
        return self.meta["fps"]*float(self.speed.get()[:-1])

    def toggle(self):
        if self.step==self.last:
            self.log.close()
            self.step=0
        if not self.playing:
            kind="ik" if self.ik else self.meta["kind"]
            i=self.selector.current()
            extra=None if self.extra is None else (self.extra[0],self.extra[1][i],self.extra[2][i])
            key="bag" if self.bag and self.bag[:2]==(kind,i) and self.extra is None else self.condition
            self.log.begin(kind,self.run["scene"]["seed"],self.curve,self.step,key,extra)
            self.log.through(self.step,self.rate()/self.meta["fps"])
        self.playing=not self.playing
        self.speed_change()
        self.start.configure(text="Ⅱ 정지" if self.playing else "▶ 재생")
        self.csv_status.configure(text="CSV 기록 중" if self.playing else "CSV 저장됨")

    def seek(self,value):
        self.log.close()
        self.csv_status.configure(text="CSV 자동 저장")
        self.playing=False
        self.start.configure(text="▶ 재생")
        self.step=max(0,min(self.last,round(float(value))))
        self.dirty=True

    def draw(self):
        d=self.data
        d.qpos[:]=self.curve[self.step]
        # Replay only. Position-dependent transforms for mesh and camera display, no integration.
        mj.mj_fwdPosition(self.model,d)
        self.renderer.update_scene(d,camera=[self.cam,"top","front","wrist_cam"][self.view.current()],
                                   scene_option=self.options)
        im=Image.fromarray(self.renderer.render())
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        scale=min(w/im.width,h/im.height)
        if scale>.1:
            size=(int(scale*im.width),int(scale*im.height))
            self.photo=ImageTk.PhotoImage(im.resize(size,Image.Resampling.BILINEAR))
            self.canvas.delete("all")
            self.canvas.create_image(w//2,h//2,image=self.photo,anchor="center")
        if self.ik:
            name=next(label for t,label in reversed(self.run["events"]) if t<=self.step)
            if "_" in name:
                i,name=name.split("_",1)
                title=obj.TITLES[int(i)]+" · "+PHASE[name]
            else:
                title=PHASE[name]
        else:
            dist=np.linalg.norm(d.xpos[self.object_ids]-d.geom_xpos[self.pads].mean(0),axis=1)
            title=f"{obj.TITLES[dist.argmin()]}  ·  {dist.min()*100:.1f} cm"
            info=f"프레임 {self.step}  ·  턱 {d.qpos[5]:.3f} rad"
            if self.extra is not None:
                i=self.selector.current()
                gap=self.extra[1][i,self.step,self.extra[0].index("pad_gap_mm")]
                info+=f"  ·  패드 {gap:.1f} mm"
                if self.step<self.last:
                    u=self.extra[2][i,self.step,6:11]
                    target,movement=[np.sqrt(np.mean(np.rad2deg(point-d.qpos[:5])**2))
                                     for point in (u,self.curve[self.step+1,:5])]
                    info+=f"  ·  적용 목표 {target:.2f}°  /  다음 이동 {movement:.2f}°"
            self.measurement.configure(text=info)
        self.stage.configure(text=title)
        if self.bag and self.extra is None:
            kind,index,loads,masks=self.bag
            caption=self.caption
            if self.meta["kind"]==kind and self.selector.current()==index:
                angle,left,right=loads[self.step]
                clip="종료" if self.step==len(masks) else f"관절 제한 {int(masks[self.step,6:].sum())}축"
                caption=(f"ROS 2 MCAP   ·   프레임 {self.step}   ·   그리퍼 {np.rad2deg(angle):.1f}°"
                         f"   ·   물체 접촉력  고정 턱 {left:.2f} N / 이동 턱 {right:.2f} N   ·   {clip}")
            self.footer.configure(text=caption)
        freq=self.meta["fps"]
        self.time.configure(text=f"{self.step/freq:.3f} / {self.last/freq:.3f} s")
        self.progress.set(self.step)
        self.dirty=False

    def update(self):
        if self.playing:
            new=min(self.last,int((perf_counter()-self.origin)*self.rate()))
            self.log.through(new,self.rate()/self.meta["fps"])
            self.dirty=self.dirty or new!=self.step
            self.step=new
            if new==self.last:
                self.seek(new)
                self.csv_status.configure(text="CSV 저장됨")
        if self.dirty:
            self.draw()
        self.timer=self.window.after(10,self.update)

    def close(self):
        self.log.close()
        self.window.after_cancel(self.timer)
        self.renderer.close()
        self.window.destroy()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--ik",action="store_true")
    mode.add_argument("--bag",type=Path,help="압축 해제한 시드별 rosbag2 폴더")
    mode.add_argument("--condition",choices=CONDITIONS,default="original",help="시작할 BC 실험 조건")
    parser.add_argument("--play",action="store_true",help="창이 열리면 한 번 재생하고 CSV 저장")
    parser.add_argument("--csv-dir",type=Path,default=CSV_ROOT,help="모든 재생 CSV를 모을 폴더")
    args=parser.parse_args()
    window=tk.Tk()
    player=Player(window,ik=args.ik,bag=args.bag,csv_root=args.csv_dir,condition=args.condition)
    if args.play:
        window.after_idle(player.toggle)
    window.mainloop()
