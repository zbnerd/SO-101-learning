"""Record a SmolVLA evaluation rerun on Windows from SO-101-learning.

Run with Python 3.12 in the same environment as eval_smolvla_4cases.py.
No training or downloads. By default replay the four cases from the
screenshot (17 to 20) using their saved FT50 checkpoint. Positional
arguments replace that seed list. --trace <trace.npz> renders again
without loading a model. Do not overwrite existing evaluation reports.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if sys.platform == "win32":
    os.environ["MUJOCO_GL"] = "glfw"

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = next((p for p in (Path.home()/"SO-101-learning", Path.cwd(), *Path(__file__).resolve().parents)
             if (p/"research/smolvla/eval_smolvla_4cases.py").is_file()
             and (p/"research/phase10_zone_freeze.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Cannot locate SO-101-learning/research/smolvla/eval_smolvla_4cases.py")
sys.path.insert(0, str(ROOT/"research/smolvla"))
import eval_smolvla_4cases as v
mj = v.mj

RUN = ROOT/"outputs/smolvla/vla4_20261228_175448_205239"
SEEDS = [4871004,4872004,4873004,4874004]
JOINTS = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
NAMES = ("어깨 회전","어깨 상하","팔꿈치","손목 굽힘","손목 회전","그리퍼")
TERMINAL = dict(collision="충돌 정지",overload="하중 초과",joint_limit="관절 한계",
                motion_limit="속도 한계",horizon="시간 종료",task_done="동작 종료")
BG="#101923"
PANEL="#1c2b39"
LINE="#405466"
WHITE="#f1f6fa"
SOFT="#b3c7d4"
MINT="#54ebc3"
ORANGE="#ffbc5e"
RED="#ff626e"
BLUE="#82bfff"


def write_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.item()),encoding="utf-8")


def source_data(run,seeds):
    cfg=json.loads((run/"settings.json").read_text(encoding="utf-8-sig"))
    code=Path(v.__file__).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(code).hexdigest()!=cfg["script_sha256"]:
        raise ValueError("The evaluator changed. Use the eval_smolvla_4cases.py from this run.")
    folder=Path(cfg["model"])
    st=(folder/"model.safetensors").stat()
    if st.st_size!=cfg["weights_size"] or st.st_mtime_ns!=cfg["weights_modified"]:
        raise ValueError("The selected checkpoint has changed since the evaluation.")
    if (cfg["task"]!=v.TASK or cfg["stride"]!=v.STRIDE or cfg["rate"]!=v.RATE.tolist()
        or cfg["mujoco"]!=mj.__version__ or cfg["scene_rev"]!=v.sim.REV):
        raise ValueError("The recorded settings do not match the evaluator.")
    with (run/"trials.csv").open(encoding="utf-8-sig",newline="") as f:
        old={int(r["seed"]):r for r in csv.DictReader(f) if r.get("wall_seconds")}
    with (run/"scenes.csv").open(encoding="utf-8-sig",newline="") as f:
        saved={int(r["seed"]):r for r in csv.DictReader(f)}
    rows={r["seed"]:r for r in v.make_scenes()}
    for seed in seeds:
        if seed not in saved or seed not in rows:
            raise ValueError(f"Unknown seed {seed}. See {run/'scenes.csv'}")
        if seed not in old:
            raise ValueError(f"No completed trial for {seed} in {run}")
        if not rows[seed]["scene"]==saved[seed]["scene"]==old[seed]["scene"]:
            raise ValueError(f"Layout mismatch for {seed}")
    return folder,[(rows[s],old[s]) for s in seeds]


class Recorder:
    """Pass through the evaluator's original steps. Never issue control commands."""
    def __init__(self,world,agent):
        self.t,self.agent=world,agent
        self.views=agent.views
        self.steps=0
        self.states=[]
        self.chunks=[]
        self.seen=[]
        self.inputs=[]
        self.contacts=[]
        self.sensors=v.Sensors(world)

    def __getattr__(self,key):
        return getattr(mj,key)

    def reset(self,seed):
        self.agent.reset(seed)
        self.take_state()

    def predict(self,q,frames):
        self.inputs.append(np.stack([frames["top"],frames["wrist_cam"]]).copy())
        self.seen.append(self.steps)
        chunk=self.agent.predict(q,frames)
        self.chunks.append(chunk.copy())
        return chunk

    def mj_step(self,m,d):
        mj.mj_step(m,d)
        self.steps+=1
        if self.steps%20==0:
            self.take_state()

    def take_state(self):
        t=self.t
        d=t.d
        if self.states and self.states[-1][0]==self.steps:
            return
        # Each full interval consumes one element from the current 15-step slice.
        if self.steps:
            raw=self.chunks[-1][((self.steps-1)//20)%v.STRIDE].copy()
        else:
            raw=np.full(6,np.nan)
        self.states.append((self.steps,float(d.time),d.qpos.copy(),d.qvel.copy(),
                            d.qpos[t.qa].copy(),d.ctrl[t.ua].copy(),raw))

    def finish(self,row,result):
        self.take_state()
        if self.steps!=result["physics_steps"] or len(self.chunks)!=result["chunks"]:
            raise RuntimeError("Recorded command count does not match the evaluation")
        t=self.t
        m=t.m
        def alarm(g):
            return g in self.sensors.walls or (
                m.body_rootid[m.geom_bodyid[g]]==m.body("base").id and g not in t.pads)
        def name(g):
            return (m.body(m.geom_bodyid[g]).name or "world")+"/"+(m.geom(g).name or str(g))
        # Read the exact final contact array before offline mj_forward refreshes it.
        for i,(a,b) in enumerate(t.d.contact.geom):
            hit=bool(alarm(a) or alarm(b))
            if not hit and not ({int(a),int(b)} & (set(t.pads)|self.sensors.floor)):
                continue
            wrench=np.zeros(6)
            mj.mj_contactForce(m,t.d,i,wrench)
            self.contacts.append(dict(pair=name(a)+" vs "+name(b),pos=t.d.contact[i].pos.tolist(),
                                      alarm=hit,normal_N=float(wrench[0])))
        data={k:np.stack(z) for k,z in zip(("step","time","qpos","qvel","actual","applied","requested"),
                                            zip(*self.states),strict=True)}
        data.update(seen=np.array(self.seen),inputs=np.stack(self.inputs),chunks=np.stack(self.chunks))
        return data


def record(world,agent,renderer,row,old,folder,run,out):
    rec=Recorder(world,agent)
    # Only this process is instrumented. No source or original result file is edited.
    with patch.object(v,"mj",rec):
        result=v.episode(world,renderer,rec,row)
    data=rec.finish(row,result)
    fields=("initial","scene","stop","contacts","physics_steps","complete")
    mismatch=[k for k in fields if str(old.get(k,""))!=str(result.get(k,""))]
    report=dict(row=row,result=result,previous=old,checkpoint=str(folder),source_run=str(run),
                mismatch=mismatch,contacts=rec.contacts,dt=float(world.m.opt.timestep),
                evaluator=str(v.__file__),mujoco=mj.__version__,stride=v.STRIDE)
    np.savez_compressed(out/"trace.npz",**data)
    write_json(out/"event.json",report)
    print(f"  {result['stop']} at {result['sim_seconds']:.4f}s  {result['contacts']}",flush=True)
    if mismatch:
        print("  RERUN DIFFERS on "+", ".join(mismatch)+". Showing the new trajectory.",flush=True)
    else:
        print("  Initial state, terminal reason, contact, physics step and success match the log.",flush=True)
    return report,data


def restore(world,data,i):
    d=world.d
    d.qpos[:]=data["qpos"][i]
    d.qvel[:]=data["qvel"][i]
    d.ctrl[world.ua]=data["applied"][i]
    d.time=float(data["time"][i])
    mj.mj_forward(world.m,d)


def project(m,d,points,w,h):
    idx=m.camera("front").id
    local=(np.atleast_2d(points)-d.cam_xpos[idx])@d.cam_xmat[idx].reshape(3,3)
    f=.5*h/np.tan(np.deg2rad(m.cam_fovy[idx])/2)
    z=-local[:,2]
    xy=np.array([w/2,h/2])+local[:,:2]*np.array([f,-f])/np.maximum(z[:,None],1e-8)
    xy[z<=0]=np.nan
    return xy


def enrich(world,data,report,out):
    world.reset(report["row"])
    tcp,block=[],[]
    for i in range(len(data["step"])):
        restore(world,data,i)
        tcp.append(world.tcp().copy())
        block.append(world.d.body("block").xpos.copy())
    data["tcp"]=np.array(tcp)
    data["block"]=np.array(block)
    data["distance"]=1000*np.linalg.norm(data["tcp"]-data["block"],axis=1)
    data["rise"]=1000*(data["block"][:,2]-data["block"][0,2])
    with (out/"control.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["physics_step","sim_s","tcp_to_cube_mm","cube_rise_mm"]+
                   [f"{kind}_{n}_rad" for kind in ("requested","applied","actual") for n in JOINTS]+
                   [name+"_"+axis+"_m" for name in ("tcp","block") for axis in "xyz"])
        for i,num in enumerate(data["step"]):
            vals=np.concatenate([data[k][i] for k in ("requested","applied","actual","tcp","block")])
            w.writerow([int(num),f"{data['time'][i]:.6f}",f"{data['distance'][i]:.3f}",f"{data['rise'][i]:.3f}"]+
                       [f"{x:.7f}" if np.isfinite(x) else "" for x in vals])


@lru_cache(None)
def font(size,bold=False):
    base=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    for path in [base/("malgunbd.ttf" if bold else "malgun.ttf"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                 base/"arial.ttf"]:
        if path.is_file():
            return ImageFont.truetype(str(path),size)
    return ImageFont.load_default(size=size)


def label(d,pos,text,size=16,color=WHITE,bold=False,anchor="lm"):
    d.text(pos,str(text),font=font(size,bold),fill=color,anchor=anchor)


def tag(d,x,y,text,color=WHITE):
    f=font(15,True)
    w=d.textlength(text,font=f)
    d.rounded_rectangle((x,y,x+w+22,y+30),radius=7,fill=BG)
    label(d,(x+11,y+14),text,15,color,True)


def contact_text(report):
    r=report["result"]
    pair=r["contacts"].split("|")[0]
    if r["stop"]=="overload":
        return "접촉 하중이 정지 기준을 넘음"
    def title(k):
        body=k.split("/")[0]
        if "world/table" in k:
            return "탁자"
        if body in ("square_bin","round_bin"):
            return "목적지 통"
        if body=="block":
            return "큐브"
        if "moving_jaw" in k:
            return "움직이는 집게"
        if "pad" in k:
            return "집게 패드"
        return {"gripper":"고정 집게","shoulder":"어깨","wrist":"손목"}.get(body,body)
    if " vs " in pair:
        return " / ".join(title(k) for k in pair.split(" vs "))
    return TERMINAL.get(r["stop"],r["stop"])


def mark(d,point,color,r):
    if not np.isfinite(point).all():
        return
    x,y=map(int,point)
    for radius,shade,thickness in [(r+1,BG,4),(r,color,3)]:
        d.ellipse((x-radius,y-radius,x+radius,y+radius),outline=shade,width=thickness)


def draw_front(t,renderer,data,report,i):
    restore(t,data,i)
    renderer.update_scene(t.d,camera="front",scene_option=t.opts)
    shot=Image.fromarray(renderer.render().copy())
    w,h=shot.size
    d=ImageDraw.Draw(shot)
    tail=project(t.m,t.d,data["tcp"][max(0,i-42):i+1],w,h)
    points=[tuple(map(int,np.rint(p))) for p in tail if np.isfinite(p).all()]
    if len(points)>1:
        d.line(points,fill=BG,width=5)
        d.line(points,fill=MINT,width=2)
    if points:
        mark(d,points[-1],MINT,7)
    mark(d,project(t.m,t.d,data["block"][i],w,h)[0],ORANGE,14)
    if i==len(data["time"])-1:
        for hit in report["contacts"]:
            if hit["alarm"] or report["result"]["stop"]=="overload":
                mark(d,project(t.m,t.d,hit["pos"],w,h)[0],RED,19)
    return shot


def dashboard(t,renderer,data,report,i):
    result=report["result"]
    time=float(data["time"][i])
    end=float(data["time"][-1])
    final=i==len(data["time"])-1
    progress=time/max(end,1e-9)
    idx=max(0,int(np.searchsorted(data["seen"],data["step"][i],side="left")-1))
    when=data["seen"][idx]*report["dt"]
    view=Image.new("RGB",(1000,740),BG)
    d=ImageDraw.Draw(view)
    label(d,(19,28),"SmolVLA",24,WHITE,True)
    label(d,(155,29),"SO-101",16,SOFT,True)
    label(d,(249,29),v.GROUPS[result["group"]],17,WHITE,True)
    label(d,(462,29),f"SEED  {result['seed']}",15,SOFT,True)
    if report["mismatch"]:
        label(d,(637,29),"원본과 차이 있음",14,ORANGE,True)
    stamp=(f"{1000*time:.2f} / {1000*end:.2f} ms" if end<.1 else f"{time:05.2f} / {end:05.2f} s")
    label(d,(980,29),stamp,20,MINT,True,"rm")
    view.paste(draw_front(t,renderer,data,report,i),(16,57))
    tag(d,28,69,"정면   |   집게 중심 궤적",MINT)
    if final:
        event=TERMINAL.get(result["stop"],result["stop"])
        if result["complete"]:
            event="성공"
        desc=contact_text(report)
        tag(d,28,494,event+("   "+desc if event!=desc else ""),MINT if result["complete"] else RED)
    elif end-time<=.6:
        tag(d,28,494,"마지막 0.6초   |   느린 재생",ORANGE)
    else:
        tag(d,28,494,"주황 원   큐브",ORANGE)
    for side,name in enumerate(("상단","손목")):
        y=57+side*244
        image=Image.fromarray(data["inputs"][idx,side]).resize((312,234),Image.Resampling.LANCZOS)
        view.paste(image,(672,y))
        tag(d,682,y+10,f"{name} 입력   {when:.2f} s",WHITE)
    d.rectangle((16,548,984,553),fill=LINE)
    d.rectangle((16,548,16+round(968*progress),553),fill=MINT)
    for s in data["seen"]:
        x=16+round(968*s*report["dt"]/max(end,1.e-9))
        d.line((x,545,x,556),fill=WHITE,width=1)
    label(d,(18,579),f"집게 중심과 큐브 중심   {data['distance'][i]:.1f} mm",16,WHITE,True)
    label(d,(352,579),f"큐브 높이 변화   {data['rise'][i]:+.1f} mm",16,WHITE,True)
    label(d,(982,579),f"모델 입력   {idx+1} / {len(data['seen'])}",16,SOFT,True,"rm")
    # Angle values in degrees. The exported CSV keeps actuator units in radians.
    for j,name in enumerate(NAMES):
        x=16+163*j
        d.rounded_rectangle((x,601,x+151,690),radius=8,fill=PANEL)
        label(d,(x+76,620),name,15,WHITE,True,"mm")
        for n,(key,color) in enumerate((("requested",ORANGE),("applied",BLUE),("actual",MINT))):
            angle=data[key][i,j]
            text=f"{np.degrees(angle):+.1f}" if np.isfinite(angle) else "..."
            label(d,(x+27+n*49,647),text,13,color,True,"mm")
        d.line((x+12,673,x+139,673),fill=LINE,width=3)
        for k,color in (("requested",ORANGE),("applied",BLUE),("actual",MINT)):
            a=data[k][i,j]
            if not np.isfinite(a):
                continue
            f=float(np.clip((a-t.lo[j])/(t.hi[j]-t.lo[j]),0,1))
            xx=x+12+round(127*f)
            if k=="actual":
                d.ellipse((xx-4,669,xx+4,677),fill=color)
            else:
                d.line((xx,666 if k=="requested" else 671,xx,675 if k=="requested" else 680),fill=color,width=3)
    label(d,(18,714),"모델 목표각",15,ORANGE,True)
    label(d,(156,714),"적용 명령각",15,BLUE,True)
    label(d,(291,714),"실제 관절각",15,MINT,True)
    label(d,(980,714),"단위 °     |     흰 눈금에서 새 행동 예측",14,SOFT,False,"rm")
    return view


def render(world,data,report,out):
    enrich(world,data,report,out)
    n=len(data["time"])
    # Bound peak memory even for a full 900-frame horizon. Keep every
    # frame in the final 0.6s, including a partial interval at the stop.
    tail=int(np.searchsorted(data["time"],float(data["time"][-1])-.6))
    indices=sorted(set([0,n-1]+list(range(0,tail,max(2,(tail+109)//110)))+list(range(tail,n))))
    film=[]
    delays=[]
    with mj.Renderer(world.m,height=480,width=640) as renderer:
        last=dashboard(world,renderer,data,report,n-1)
        last.save(out/"stop.png")
        palette=last.quantize(colors=244,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
        # Reserve accent colors and keep a fixed palette to avoid flicker.
        table=palette.getpalette()[:244*3]
        table+=([0]*(244*3-len(table)))
        for hexcolor in (BG,PANEL,LINE,WHITE,SOFT,MINT,ORANGE,RED,BLUE,"#000000","#ffffff","#a7cbd2"):
            table.extend(bytes.fromhex(hexcolor[1:]))
        palette.putpalette(table)
        for j,i in enumerate(indices):
            image=last if i==n-1 else dashboard(world,renderer,data,report,i)
            film.append(image.quantize(palette=palette,dither=Image.Dither.NONE))
            if j==len(indices)-1:
                delays.append(2000)
            else:
                delta=data["time"][indices[j+1]]-data["time"][i]
                ms=1000*delta*(3 if i>=tail else 1)
                delays.append(max(30,int(round(ms/10)*10))+(450 if i==0 else 0))
        gif=out/"motion.gif"
        film[0].save(gif,save_all=True,append_images=film[1:],duration=delays,loop=0,
                     optimize=False,disposal=1)
        with Image.open(gif) as check:
            check.seek(check.n_frames-1)
            check.load()
        print("  GIF",gif,flush=True)
    return last.resize((750,555),Image.Resampling.LANCZOS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds",type=int,nargs="*",help="Defaults to the four trials in rows 17 to 20")
    p.add_argument("--run",type=Path,default=RUN,help="Original folder containing trials.csv and settings.json")
    p.add_argument("--trace",type=Path,help="Re-render a saved trace.npz without loading a policy")
    p.add_argument("--output",type=Path,default=ROOT/"outputs/smolvla_replays")
    args=p.parse_args()
    if args.trace and args.seeds:
        p.error("Choose either an existing trace or seeds")
    out=args.output.resolve()/datetime.now().strftime("replay_%Y%m%d_%H%M%S_%f")
    print("Output:",out,flush=True)
    if args.trace:
        report=json.loads(args.trace.with_name("event.json").read_text(encoding="utf-8"))
        if report["mujoco"]!=mj.__version__:
            raise RuntimeError("The MuJoCo version changed.")
        with np.load(args.trace,allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        out.mkdir(parents=True,exist_ok=False)
        render(v.World(v.ASSETS),data,report,out)
        return
    run=args.run.resolve()
    seeds=list(dict.fromkeys(args.seeds or SEEDS))
    folder,jobs=source_data(run,seeds)
    print("Checkpoint:",folder,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    world=v.World(v.ASSETS)
    agent=v.Agent(folder)
    panels=[]
    for j,(row,old) in enumerate(jobs,1):
        print(f"[{j}/{len(jobs)}] seed={row['seed']}  original={old['stop']} {old['contacts']}",flush=True)
        dest=out/str(row["seed"])
        dest.mkdir()
        # Use the evaluator's original render dimensions. Draw the GIF only
        # after the run so extra rendering cannot affect policy input or timing.
        with mj.Renderer(world.m,height=192,width=256) as renderer:
            report,data=record(world,agent,renderer,row,old,folder,run,dest)
        panel=render(world,data,report,dest)
        if len(jobs)<=8:
            panels.append(panel)
        del data
    if len(panels)>1:
        board=Image.new("RGB",(1500,555*((len(panels)+1)//2)),BG)
        for j,panel in enumerate(panels):
            board.paste(panel,(750*(j%2),555*(j//2)))
        board.save(out/"stops.png")
        print("Stop frames:",out/"stops.png")
    print("Done:",out,flush=True)


if __name__=="__main__":
    main()
